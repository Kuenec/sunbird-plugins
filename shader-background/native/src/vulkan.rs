//! Vulkan side of theme background shaders on Linux: an explicit Vulkan layer
//! living in this library, which draws the theme's shader as GPUI's window
//! pass begins.
//!
//! [`register`] writes the layer's manifest into the Sunbird home and names
//! it in the loader's environment before Discord's own code runs, so the
//! instance wgpu creates goes through it. Every call it doesn't intercept
//! goes straight to the next layer or driver.
//!
//! wgpu begins GPUI's window pass with `vkCmdBeginRenderPass`, clearing its
//! one color attachment to transparent. While a renderer draw is armed on
//! this thread ([`arm`]), the layer swaps that clear for the theme's opaque
//! base color and, once the shader is ready, draws a fullscreen triangle with
//! it before GPUI's own draws. The window pass is told apart from GPUI's
//! other passes by what it draws into: an image of the largest swapchain,
//! which leaves popups and offscreen textures alone. The layer follows
//! swapchain images through their views into framebuffers, or into the
//! attachments an imageless framebuffer gets when the pass begins.
//!
//! A shader with a `state` pass draws it first, before the window pass
//! begins since passes don't nest, into one of two textures the layer makes,
//! reading the other: the frame before. The window pass then reads what it
//! drew. The textures stay in the general layout, and the state pass's own
//! dependencies order it against the frames around it.
//!
//! `SUNBIRD_VULKAN_LAYER=0` leaves the layer out. GPUI's OpenGL fallback
//! draws no background.

use std::{
   cell::Cell,
   ffi::{
      CStr,
      OsStr,
      c_char,
      c_void,
   },
   os::unix::ffi::OsStrExt,
   panic::AssertUnwindSafe,
   path::{
      Path,
      PathBuf,
   },
   sync::{
      Mutex,
      MutexGuard,
      PoisonError,
      atomic::{
         AtomicBool,
         AtomicU64,
         AtomicUsize,
         Ordering,
      },
   },
};

use crate::{
   background::{
      Job,
      Program,
      cannot_draw,
      fail,
      job,
   },
   blur,
   events,
   input::{
      self,
      Input,
      Window,
   },
   picture::Picture,
   shader::{
      Bytecode,
      PUSH_BYTES,
      SPIRV_PARAM_SET,
      Uniforms,
      buffer_blank,
      buffer_size,
   },
};

const LAYER_NAME: &str = "VK_LAYER_SUNBIRD_background";
/// What the manifest names [`sunbird_vk_negotiate_layer`] by.
const NEGOTIATE: &str = "sunbird_vk_negotiate_layer";
const MANIFEST: &str = "sunbird_background.json";

const SUCCESS: i32 = 0;
const INCOMPLETE: i32 = 5;
const ERROR_INITIALIZATION_FAILED: i32 = -3;

/// `VkStructureType` values.
mod ty {
   pub const MEMORY_ALLOCATE_INFO: u32 = 5;
   pub const BUFFER_CREATE_INFO: u32 = 12;
   pub const IMAGE_CREATE_INFO: u32 = 14;
   pub const IMAGE_VIEW_CREATE_INFO: u32 = 15;
   pub const SHADER_MODULE_CREATE_INFO: u32 = 16;
   pub const PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
   pub const PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: u32 = 19;
   pub const PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: u32 = 20;
   pub const PIPELINE_VIEWPORT_STATE_CREATE_INFO: u32 = 22;
   pub const PIPELINE_RASTERIZATION_STATE_CREATE_INFO: u32 = 23;
   pub const PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: u32 = 24;
   pub const PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO: u32 = 25;
   pub const PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: u32 = 26;
   pub const PIPELINE_DYNAMIC_STATE_CREATE_INFO: u32 = 27;
   pub const GRAPHICS_PIPELINE_CREATE_INFO: u32 = 28;
   pub const PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
   pub const DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
   pub const DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
   pub const DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
   pub const WRITE_DESCRIPTOR_SET: u32 = 35;
   pub const FRAMEBUFFER_CREATE_INFO: u32 = 37;
   pub const RENDER_PASS_CREATE_INFO: u32 = 38;
   pub const RENDER_PASS_BEGIN_INFO: u32 = 43;
   pub const IMAGE_MEMORY_BARRIER: u32 = 45;
   pub const MEMORY_BARRIER: u32 = 46;
   pub const LOADER_INSTANCE_CREATE_INFO: u32 = 47;
   pub const LOADER_DEVICE_CREATE_INFO: u32 = 48;
   pub const RENDER_PASS_ATTACHMENT_BEGIN_INFO: u32 = 1_000_108_003;
}

/// `VK_LAYER_LINK_INFO`: the chain info that carries the next layer.
const LAYER_LINK_INFO: u32 = 0;
const ATTACHMENT_LOAD_OP_CLEAR: u32 = 1;
const FRAMEBUFFER_CREATE_IMAGELESS: u32 = 0x1;
const SUBPASS_CONTENTS_INLINE: u32 = 0;
const PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
const SHADER_STAGE_VERTEX: u32 = 0x1;
const SHADER_STAGE_FRAGMENT: u32 = 0x10;
const PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: u32 = 3;
const DYNAMIC_STATE_VIEWPORT: u32 = 0;
const DYNAMIC_STATE_SCISSOR: u32 = 1;
const BLEND_FACTOR_ZERO: u32 = 0;
const BLEND_FACTOR_ONE: u32 = 1;
const BLEND_FACTOR_SRC_ALPHA: u32 = 6;
const BLEND_OP_ADD: u32 = 0;
const COLOR_WRITE_ALL: u32 = 0b1111;
const ATTACHMENT_LOAD_OP_DONT_CARE: u32 = 2;
const ATTACHMENT_STORE_OP_STORE: u32 = 0;
const ATTACHMENT_STORE_OP_DONT_CARE: u32 = 1;
const IMAGE_LAYOUT_UNDEFINED: u32 = 0;
const IMAGE_LAYOUT_GENERAL: u32 = 1;
const SUBPASS_EXTERNAL: u32 = u32::MAX;
const QUEUE_FAMILY_IGNORED: u32 = u32::MAX;
const FORMAT_R8G8B8A8_UNORM: u32 = 37;
const FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
const IMAGE_TYPE_2D: u32 = 1;
const IMAGE_VIEW_TYPE_2D: u32 = 1;
const IMAGE_ASPECT_COLOR: u32 = 0x1;
const IMAGE_USAGE_TRANSFER_DST: u32 = 0x2;
const IMAGE_USAGE_SAMPLED: u32 = 0x4;
const IMAGE_USAGE_COLOR_ATTACHMENT: u32 = 0x10;
const MEMORY_PROPERTY_DEVICE_LOCAL: u32 = 0x1;
const MEMORY_PROPERTY_HOST_VISIBLE: u32 = 0x2;
const MEMORY_PROPERTY_HOST_COHERENT: u32 = 0x4;
const BUFFER_USAGE_TRANSFER_SRC: u32 = 0x1;
const BUFFER_USAGE_TRANSFER_DST: u32 = 0x2;
const BUFFER_USAGE_UNIFORM: u32 = 0x10;
const DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
const STAGE_TOP_OF_PIPE: u32 = 0x1;
const STAGE_FRAGMENT_SHADER: u32 = 0x80;
const STAGE_COLOR_ATTACHMENT_OUTPUT: u32 = 0x400;
const STAGE_TRANSFER: u32 = 0x1000;
const ACCESS_UNIFORM_READ: u32 = 0x8;
const ACCESS_SHADER_READ: u32 = 0x20;
const ACCESS_COLOR_ATTACHMENT_READ: u32 = 0x80;
const ACCESS_COLOR_ATTACHMENT_WRITE: u32 = 0x100;
const ACCESS_TRANSFER_WRITE: u32 = 0x1000;
/// The `@binding` the shader reads the buffer `state` draws at, in set 0.
const BUFFER_BINDING: u32 = 1;
/// The `@binding` the shader reads the theme's picture at, in set 0.
const IMAGE_BINDING: u32 = 2;
/// What the `state` pass draws into: one of the buffer's textures, cleared
/// first, every pixel of it, unblended.
const STATE_SHAPE: WindowPass = WindowPass {
   color:   0,
   samples: 1,
   format:  FORMAT_R16G16B16A16_SFLOAT,
   load_op: ATTACHMENT_LOAD_OP_CLEAR,
};
/// The bytes of [`Uniforms`] a draw pushes, within the 128 every device
/// takes.
const PUSH_SIZE: u32 = {
   assert!(PUSH_BYTES <= 128);
   PUSH_BYTES as u32
};
/// Window draws between retiring a pipeline and destroying it, far more than
/// the frames wgpu keeps in flight.
const RETIRE_FRAMES: u64 = 16;
/// Armed draws in a row whose window pass missed the hook before that is
/// logged.
const MISSED_LIMIT: usize = 120;
/// Render pass shapes logged as they are created, for reports from machines
/// this was never run on.
const LOGGED_PASSES: usize = 24;
/// Passes logged as armed draws begin them without being the window pass,
/// for the same reports.
const NOTED_PASSES: usize = 16;

/// A dispatchable handle: `VkInstance`, `VkPhysicalDevice`, `VkDevice` or
/// `VkCommandBuffer`.
type Handle = *mut c_void;
type VoidFn = unsafe extern "system" fn();
type GipaFn = unsafe extern "system" fn(Handle, *const c_char) -> Option<VoidFn>;
type CreateInstanceFn =
   unsafe extern "system" fn(*const Chained, *const c_void, *mut Handle) -> i32;
type DestroyInstanceFn = unsafe extern "system" fn(Handle, *const c_void);
type CreateDeviceFn =
   unsafe extern "system" fn(Handle, *const Chained, *const c_void, *mut Handle) -> i32;
type DestroyDeviceFn = unsafe extern "system" fn(Handle, *const c_void);
type CreateFn<Info> =
   unsafe extern "system" fn(Handle, *const Info, *const c_void, *mut u64) -> i32;
type DestroyFn = unsafe extern "system" fn(Handle, u64, *const c_void);
type CreatePipelinesFn = unsafe extern "system" fn(
   Handle,
   u64,
   u32,
   *const GraphicsPipelineCreateInfo,
   *const c_void,
   *mut u64,
) -> i32;
type GetSwapchainImagesFn = unsafe extern "system" fn(Handle, u64, *mut u32, *mut u64) -> i32;
type BeginRenderPassFn = unsafe extern "system" fn(Handle, *const RenderPassBeginInfo, u32);
type BindPipelineFn = unsafe extern "system" fn(Handle, u32, u64);
type PushConstantsFn = unsafe extern "system" fn(Handle, u64, u32, u32, u32, *const c_void);
type DrawFn = unsafe extern "system" fn(Handle, u32, u32, u32, u32);
type EndRenderPassFn = unsafe extern "system" fn(Handle);
type BindSetsFn =
   unsafe extern "system" fn(Handle, u32, u64, u32, u32, *const u64, u32, *const u32);
type SetViewportFn = unsafe extern "system" fn(Handle, u32, u32, *const Viewport);
type SetScissorFn = unsafe extern "system" fn(Handle, u32, u32, *const Rect);
type PipelineBarrierFn = unsafe extern "system" fn(
   Handle,
   u32,
   u32,
   u32,
   u32,
   *const c_void,
   u32,
   *const c_void,
   u32,
   *const ImageBarrier,
);
type ClearColorImageFn =
   unsafe extern "system" fn(Handle, u64, u32, *const [u32; 4], u32, *const Subresources);
type ImageRequirementsFn = unsafe extern "system" fn(Handle, u64, *mut MemoryRequirements);
type BindImageMemoryFn = unsafe extern "system" fn(Handle, u64, u64, u64) -> i32;
type AllocateSetsFn = unsafe extern "system" fn(Handle, *const SetAllocateInfo, *mut u64) -> i32;
type UpdateSetsFn = unsafe extern "system" fn(Handle, u32, *const WriteSet, u32, *const c_void);
type MemoryPropertiesFn = unsafe extern "system" fn(Handle, *mut MemoryProperties);
type MapMemoryFn = unsafe extern "system" fn(Handle, u64, u64, u64, u32, *mut *mut c_void) -> i32;
type UnmapMemoryFn = unsafe extern "system" fn(Handle, u64);
type CopyBufferToImageFn =
   unsafe extern "system" fn(Handle, u64, u64, u32, u32, *const BufferImageCopy);
type UpdateBufferFn = unsafe extern "system" fn(Handle, u64, u64, u64, *const c_void);

/// The `sType` and `pNext` every chained Vulkan struct starts with.
#[repr(C)]
struct Chained {
   s_type: u32,
   next:   *const Self,
}

/// `VkLayerInstanceCreateInfo` and `VkLayerDeviceCreateInfo` holding
/// `VK_LAYER_LINK_INFO`.
#[repr(C)]
struct LayerCreateInfo<Link> {
   s_type:   u32,
   next:     *const Chained,
   function: u32,
   link:     *mut Link,
}

/// `VkLayerInstanceLink`.
#[repr(C)]
struct InstanceLink {
   next:                *mut Self,
   get_instance_proc:   Option<GipaFn>,
   get_physical_device: *const c_void,
}

/// `VkLayerDeviceLink`.
#[repr(C)]
struct DeviceLink {
   next:              *mut Self,
   get_instance_proc: Option<GipaFn>,
   get_device_proc:   Option<GipaFn>,
}

/// `VkNegotiateLayerInterface`.
#[repr(C)]
pub struct NegotiateLayerInterface {
   s_type:              u32,
   next:                *mut c_void,
   version:             u32,
   get_instance_proc:   Option<GipaFn>,
   get_device_proc:     Option<GipaFn>,
   get_physical_device: *const c_void,
}

#[repr(C)]
struct AttachmentDescription {
   flags:            u32,
   format:           u32,
   samples:          u32,
   load_op:          u32,
   store_op:         u32,
   stencil_load_op:  u32,
   stencil_store_op: u32,
   initial_layout:   u32,
   final_layout:     u32,
}

#[repr(C)]
struct AttachmentReference {
   attachment: u32,
   layout:     u32,
}

#[repr(C)]
struct SubpassDescription {
   flags:          u32,
   bind_point:     u32,
   input_count:    u32,
   inputs:         *const AttachmentReference,
   color_count:    u32,
   colors:         *const AttachmentReference,
   resolves:       *const AttachmentReference,
   depth:          *const AttachmentReference,
   preserve_count: u32,
   preserves:      *const u32,
}

#[repr(C)]
struct RenderPassCreateInfo {
   s_type:           u32,
   next:             *const c_void,
   flags:            u32,
   attachment_count: u32,
   attachments:      *const AttachmentDescription,
   subpass_count:    u32,
   subpasses:        *const SubpassDescription,
   dependency_count: u32,
   dependencies:     *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
   x:      i32,
   y:      i32,
   width:  u32,
   height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RenderPassBeginInfo {
   s_type:       u32,
   next:         *const c_void,
   render_pass:  u64,
   framebuffer:  u64,
   area:         Rect,
   clear_count:  u32,
   /// `VkClearValue`s, unions of 16 bytes.
   clear_values: *const [u32; 4],
}

/// The start of `VkSwapchainCreateInfoKHR`, up to its extent.
#[repr(C)]
struct SwapchainCreateInfo {
   s_type:      u32,
   next:        *const c_void,
   flags:       u32,
   surface:     u64,
   min_images:  u32,
   format:      u32,
   color_space: u32,
   width:       u32,
   height:      u32,
}

#[repr(C)]
struct ImageViewCreateInfo {
   s_type:     u32,
   next:       *const c_void,
   flags:      u32,
   image:      u64,
   view_type:  u32,
   format:     u32,
   /// `VkComponentMapping`, the identity when zero.
   components: [u32; 4],
   range:      Subresources,
}

/// `VkImageSubresourceRange`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Subresources {
   aspect:      u32,
   base_mip:    u32,
   mip_count:   u32,
   base_layer:  u32,
   layer_count: u32,
}

/// The one mip and layer of a color image.
const COLOR_IMAGE: Subresources = Subresources {
   aspect:      IMAGE_ASPECT_COLOR,
   base_mip:    0,
   mip_count:   1,
   base_layer:  0,
   layer_count: 1,
};

#[repr(C)]
struct ImageCreateInfo {
   s_type:         u32,
   next:           *const c_void,
   flags:          u32,
   image_type:     u32,
   format:         u32,
   extent:         [u32; 3],
   mip_levels:     u32,
   array_layers:   u32,
   samples:        u32,
   tiling:         u32,
   usage:          u32,
   sharing_mode:   u32,
   queue_count:    u32,
   queues:         *const u32,
   initial_layout: u32,
}

#[repr(C)]
struct MemoryRequirements {
   size:      u64,
   alignment: u64,
   type_bits: u32,
}

#[repr(C)]
struct BufferCreateInfo {
   s_type:       u32,
   next:         *const c_void,
   flags:        u32,
   size:         u64,
   usage:        u32,
   sharing_mode: u32,
   queue_count:  u32,
   queues:       *const u32,
}

/// `VkBufferImageCopy`.
#[repr(C)]
struct BufferImageCopy {
   offset:       u64,
   row_length:   u32,
   image_height: u32,
   /// `VkImageSubresourceLayers`: aspect, mip, first layer, layer count.
   layers:       [u32; 4],
   image_offset: [i32; 3],
   extent:       [u32; 3],
}

#[repr(C)]
struct MemoryAllocateInfo {
   s_type:     u32,
   next:       *const c_void,
   size:       u64,
   type_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryType {
   flags: u32,
   heap:  u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryHeap {
   size:  u64,
   flags: u32,
}

/// `VkPhysicalDeviceMemoryProperties`.
#[repr(C)]
struct MemoryProperties {
   type_count: u32,
   types:      [MemoryType; 32],
   heap_count: u32,
   heaps:      [MemoryHeap; 16],
}

#[repr(C)]
struct SubpassDependency {
   src_subpass: u32,
   dst_subpass: u32,
   src_stages:  u32,
   dst_stages:  u32,
   src_access:  u32,
   dst_access:  u32,
   flags:       u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Viewport {
   x:         f32,
   y:         f32,
   width:     f32,
   height:    f32,
   min_depth: f32,
   max_depth: f32,
}

#[repr(C)]
struct ImageBarrier {
   s_type:     u32,
   next:       *const c_void,
   src_access: u32,
   dst_access: u32,
   old_layout: u32,
   new_layout: u32,
   src_queue:  u32,
   dst_queue:  u32,
   image:      u64,
   range:      Subresources,
}

#[repr(C)]
struct SetLayoutBinding {
   binding:  u32,
   kind:     u32,
   count:    u32,
   stages:   u32,
   samplers: *const u64,
}

#[repr(C)]
struct SetLayoutCreateInfo {
   s_type:   u32,
   next:     *const c_void,
   flags:    u32,
   count:    u32,
   bindings: *const SetLayoutBinding,
}

#[repr(C)]
struct PoolSize {
   kind:  u32,
   count: u32,
}

#[repr(C)]
struct PoolCreateInfo {
   s_type:     u32,
   next:       *const c_void,
   flags:      u32,
   max_sets:   u32,
   size_count: u32,
   sizes:      *const PoolSize,
}

#[repr(C)]
struct SetAllocateInfo {
   s_type:  u32,
   next:    *const c_void,
   pool:    u64,
   count:   u32,
   layouts: *const u64,
}

/// `VkDescriptorImageInfo`.
#[repr(C)]
struct ImageInfo {
   sampler: u64,
   view:    u64,
   layout:  u32,
}

/// `VkDescriptorBufferInfo`.
#[repr(C)]
struct BufferInfo {
   buffer: u64,
   offset: u64,
   range:  u64,
}

/// `VkWriteDescriptorSet`.
#[repr(C)]
struct WriteSet {
   s_type:      u32,
   next:        *const c_void,
   set:         u64,
   binding:     u32,
   element:     u32,
   count:       u32,
   kind:        u32,
   images:      *const ImageInfo,
   buffers:     *const BufferInfo,
   texel_views: *const u64,
}

/// `VkMemoryBarrier`.
#[repr(C)]
struct MemoryBarrier {
   s_type:     u32,
   next:       *const c_void,
   src_access: u32,
   dst_access: u32,
}

#[repr(C)]
struct FramebufferCreateInfo {
   s_type:           u32,
   next:             *const c_void,
   flags:            u32,
   render_pass:      u64,
   attachment_count: u32,
   attachments:      *const u64,
   width:            u32,
   height:           u32,
   layers:           u32,
}

/// `VkRenderPassAttachmentBeginInfo`: an imageless framebuffer's views.
#[repr(C)]
struct AttachmentBeginInfo {
   s_type: u32,
   next:   *const c_void,
   count:  u32,
   views:  *const u64,
}

#[repr(C)]
struct WaylandSurfaceCreateInfo {
   s_type:  u32,
   next:    *const c_void,
   flags:   u32,
   display: *mut c_void,
   surface: *mut c_void,
}

#[repr(C)]
struct XcbSurfaceCreateInfo {
   s_type:     u32,
   next:       *const c_void,
   flags:      u32,
   connection: *mut c_void,
   window:     u32,
}

#[repr(C)]
struct XlibSurfaceCreateInfo {
   s_type:  u32,
   next:    *const c_void,
   flags:   u32,
   display: *mut c_void,
   window:  std::ffi::c_ulong,
}

#[repr(C)]
struct ShaderModuleCreateInfo {
   s_type:    u32,
   next:      *const c_void,
   flags:     u32,
   code_size: usize,
   code:      *const u32,
}

#[repr(C)]
struct PushConstantRange {
   stages: u32,
   offset: u32,
   size:   u32,
}

#[repr(C)]
struct PipelineLayoutCreateInfo {
   s_type:         u32,
   next:           *const c_void,
   flags:          u32,
   set_count:      u32,
   sets:           *const u64,
   constant_count: u32,
   constants:      *const PushConstantRange,
}

#[repr(C)]
struct ShaderStage {
   s_type:         u32,
   next:           *const c_void,
   flags:          u32,
   stage:          u32,
   module:         u64,
   name:           *const c_char,
   specialization: *const c_void,
}

#[repr(C)]
struct VertexInputState {
   s_type:          u32,
   next:            *const c_void,
   flags:           u32,
   binding_count:   u32,
   bindings:        *const c_void,
   attribute_count: u32,
   attributes:      *const c_void,
}

#[repr(C)]
struct InputAssemblyState {
   s_type:            u32,
   next:              *const c_void,
   flags:             u32,
   topology:          u32,
   primitive_restart: u32,
}

#[repr(C)]
struct ViewportState {
   s_type:         u32,
   next:           *const c_void,
   flags:          u32,
   viewport_count: u32,
   viewports:      *const c_void,
   scissor_count:  u32,
   scissors:       *const c_void,
}

#[repr(C)]
struct RasterizationState {
   s_type:        u32,
   next:          *const c_void,
   flags:         u32,
   depth_clamp:   u32,
   discard:       u32,
   polygon_mode:  u32,
   cull_mode:     u32,
   front_face:    u32,
   depth_bias:    u32,
   bias_constant: f32,
   bias_clamp:    f32,
   bias_slope:    f32,
   line_width:    f32,
}

#[repr(C)]
struct MultisampleState {
   s_type:             u32,
   next:               *const c_void,
   flags:              u32,
   samples:            u32,
   sample_shading:     u32,
   min_sample_shading: f32,
   sample_mask:        *const u32,
   alpha_to_coverage:  u32,
   alpha_to_one:       u32,
}

#[repr(C)]
struct StencilOpState {
   fail:         u32,
   pass:         u32,
   depth_fail:   u32,
   compare:      u32,
   compare_mask: u32,
   write_mask:   u32,
   reference:    u32,
}

#[repr(C)]
struct DepthStencilState {
   s_type:        u32,
   next:          *const c_void,
   flags:         u32,
   depth_test:    u32,
   depth_write:   u32,
   depth_compare: u32,
   depth_bounds:  u32,
   stencil_test:  u32,
   front:         StencilOpState,
   back:          StencilOpState,
   min_bounds:    f32,
   max_bounds:    f32,
}

#[repr(C)]
struct ColorBlendAttachment {
   enable:     u32,
   src_color:  u32,
   dst_color:  u32,
   color_op:   u32,
   src_alpha:  u32,
   dst_alpha:  u32,
   alpha_op:   u32,
   write_mask: u32,
}

#[repr(C)]
struct ColorBlendState {
   s_type:           u32,
   next:             *const c_void,
   flags:            u32,
   logic_op_enable:  u32,
   logic_op:         u32,
   attachment_count: u32,
   attachments:      *const ColorBlendAttachment,
   constants:        [f32; 4],
}

#[repr(C)]
struct DynamicState {
   s_type: u32,
   next:   *const c_void,
   flags:  u32,
   count:  u32,
   states: *const u32,
}

#[repr(C)]
struct GraphicsPipelineCreateInfo {
   s_type:         u32,
   next:           *const c_void,
   flags:          u32,
   stage_count:    u32,
   stages:         *const ShaderStage,
   vertex_input:   *const VertexInputState,
   input_assembly: *const InputAssemblyState,
   tessellation:   *const c_void,
   viewport:       *const ViewportState,
   rasterization:  *const RasterizationState,
   multisample:    *const MultisampleState,
   depth_stencil:  *const DepthStencilState,
   color_blend:    *const ColorBlendState,
   dynamic:        *const DynamicState,
   layout:         u64,
   render_pass:    u64,
   subpass:        u32,
   base_pipeline:  u64,
   base_index:     i32,
}

/// What the next layer or driver does for the device calls this layer
/// intercepts or makes.
#[derive(Clone, Copy)]
struct Next {
   destroy_device:          Option<DestroyDeviceFn>,
   create_render_pass:      Option<CreateFn<RenderPassCreateInfo>>,
   destroy_render_pass:     Option<DestroyFn>,
   create_swapchain:        Option<CreateFn<SwapchainCreateInfo>>,
   destroy_swapchain:       Option<DestroyFn>,
   get_swapchain_images:    Option<GetSwapchainImagesFn>,
   create_image_view:       Option<CreateFn<ImageViewCreateInfo>>,
   destroy_image_view:      Option<DestroyFn>,
   create_framebuffer:      Option<CreateFn<FramebufferCreateInfo>>,
   destroy_framebuffer:     Option<DestroyFn>,
   begin_render_pass:       Option<BeginRenderPassFn>,
   create_shader_module:    Option<CreateFn<ShaderModuleCreateInfo>>,
   destroy_shader_module:   Option<DestroyFn>,
   create_pipeline_layout:  Option<CreateFn<PipelineLayoutCreateInfo>>,
   destroy_pipeline_layout: Option<DestroyFn>,
   create_pipelines:        Option<CreatePipelinesFn>,
   destroy_pipeline:        Option<DestroyFn>,
   bind_pipeline:           Option<BindPipelineFn>,
   push_constants:          Option<PushConstantsFn>,
   draw:                    Option<DrawFn>,
   end_render_pass:         Option<EndRenderPassFn>,
   bind_sets:               Option<BindSetsFn>,
   set_viewport:            Option<SetViewportFn>,
   set_scissor:             Option<SetScissorFn>,
   pipeline_barrier:        Option<PipelineBarrierFn>,
   clear_color_image:       Option<ClearColorImageFn>,
   create_image:            Option<CreateFn<ImageCreateInfo>>,
   destroy_image:           Option<DestroyFn>,
   image_requirements:      Option<ImageRequirementsFn>,
   allocate_memory:         Option<CreateFn<MemoryAllocateInfo>>,
   free_memory:             Option<DestroyFn>,
   bind_image_memory:       Option<BindImageMemoryFn>,
   create_set_layout:       Option<CreateFn<SetLayoutCreateInfo>>,
   destroy_set_layout:      Option<DestroyFn>,
   create_pool:             Option<CreateFn<PoolCreateInfo>>,
   destroy_pool:            Option<DestroyFn>,
   allocate_sets:           Option<AllocateSetsFn>,
   update_sets:             Option<UpdateSetsFn>,
   create_buffer:           Option<CreateFn<BufferCreateInfo>>,
   destroy_buffer:          Option<DestroyFn>,
   buffer_requirements:     Option<ImageRequirementsFn>,
   bind_buffer_memory:      Option<BindImageMemoryFn>,
   map_memory:              Option<MapMemoryFn>,
   unmap_memory:            Option<UnmapMemoryFn>,
   copy_buffer_to_image:    Option<CopyBufferToImageFn>,
   update_buffer:           Option<UpdateBufferFn>,
}

impl Next {
   /// # Safety
   ///
   /// `gdpa` is the next layer's `vkGetDeviceProcAddr` and `device` a device
   /// it created.
   unsafe fn load(gdpa: GipaFn, device: Handle) -> Self {
      // SAFETY: forwarded from the caller; each name's signature is the
      // field's.
      unsafe {
         Self {
            destroy_device:          proc(gdpa, device, c"vkDestroyDevice"),
            create_render_pass:      proc(gdpa, device, c"vkCreateRenderPass"),
            destroy_render_pass:     proc(gdpa, device, c"vkDestroyRenderPass"),
            create_swapchain:        proc(gdpa, device, c"vkCreateSwapchainKHR"),
            destroy_swapchain:       proc(gdpa, device, c"vkDestroySwapchainKHR"),
            get_swapchain_images:    proc(gdpa, device, c"vkGetSwapchainImagesKHR"),
            create_image_view:       proc(gdpa, device, c"vkCreateImageView"),
            destroy_image_view:      proc(gdpa, device, c"vkDestroyImageView"),
            create_framebuffer:      proc(gdpa, device, c"vkCreateFramebuffer"),
            destroy_framebuffer:     proc(gdpa, device, c"vkDestroyFramebuffer"),
            begin_render_pass:       proc(gdpa, device, c"vkCmdBeginRenderPass"),
            create_shader_module:    proc(gdpa, device, c"vkCreateShaderModule"),
            destroy_shader_module:   proc(gdpa, device, c"vkDestroyShaderModule"),
            create_pipeline_layout:  proc(gdpa, device, c"vkCreatePipelineLayout"),
            destroy_pipeline_layout: proc(gdpa, device, c"vkDestroyPipelineLayout"),
            create_pipelines:        proc(gdpa, device, c"vkCreateGraphicsPipelines"),
            destroy_pipeline:        proc(gdpa, device, c"vkDestroyPipeline"),
            bind_pipeline:           proc(gdpa, device, c"vkCmdBindPipeline"),
            push_constants:          proc(gdpa, device, c"vkCmdPushConstants"),
            draw:                    proc(gdpa, device, c"vkCmdDraw"),
            end_render_pass:         proc(gdpa, device, c"vkCmdEndRenderPass"),
            bind_sets:               proc(gdpa, device, c"vkCmdBindDescriptorSets"),
            set_viewport:            proc(gdpa, device, c"vkCmdSetViewport"),
            set_scissor:             proc(gdpa, device, c"vkCmdSetScissor"),
            pipeline_barrier:        proc(gdpa, device, c"vkCmdPipelineBarrier"),
            clear_color_image:       proc(gdpa, device, c"vkCmdClearColorImage"),
            create_image:            proc(gdpa, device, c"vkCreateImage"),
            destroy_image:           proc(gdpa, device, c"vkDestroyImage"),
            image_requirements:      proc(gdpa, device, c"vkGetImageMemoryRequirements"),
            allocate_memory:         proc(gdpa, device, c"vkAllocateMemory"),
            free_memory:             proc(gdpa, device, c"vkFreeMemory"),
            bind_image_memory:       proc(gdpa, device, c"vkBindImageMemory"),
            create_set_layout:       proc(gdpa, device, c"vkCreateDescriptorSetLayout"),
            destroy_set_layout:      proc(gdpa, device, c"vkDestroyDescriptorSetLayout"),
            create_pool:             proc(gdpa, device, c"vkCreateDescriptorPool"),
            destroy_pool:            proc(gdpa, device, c"vkDestroyDescriptorPool"),
            allocate_sets:           proc(gdpa, device, c"vkAllocateDescriptorSets"),
            update_sets:             proc(gdpa, device, c"vkUpdateDescriptorSets"),
            create_buffer:           proc(gdpa, device, c"vkCreateBuffer"),
            destroy_buffer:          proc(gdpa, device, c"vkDestroyBuffer"),
            buffer_requirements:     proc(gdpa, device, c"vkGetBufferMemoryRequirements"),
            bind_buffer_memory:      proc(gdpa, device, c"vkBindBufferMemory"),
            map_memory:              proc(gdpa, device, c"vkMapMemory"),
            unmap_memory:            proc(gdpa, device, c"vkUnmapMemory"),
            copy_buffer_to_image:    proc(gdpa, device, c"vkCmdCopyBufferToImage"),
            update_buffer:           proc(gdpa, device, c"vkCmdUpdateBuffer"),
         }
      }
   }
}

/// A render pass the background can draw into: one subpass with one color
/// attachment.
#[derive(Clone, Copy, Debug)]
struct WindowPass {
   /// The color attachment's index, which its clear value has too.
   color:   u32,
   samples: u32,
   format:  u32,
   load_op: u32,
}

/// What a pass an armed draw begins draws into.
struct Begun {
   shape:     Option<WindowPass>,
   /// The extent of the swapchain its color attachment is an image of.
   swapchain: Option<[u32; 2]>,
   /// The `VkSurfaceKHR` that swapchain presents to, 0 when unknown.
   surface:   u64,
   window:    bool,
}

struct Swapchain {
   handle:  u64,
   extent:  [u32; 2],
   /// The `VkSurfaceKHR` it presents to.
   surface: u64,
}

/// One theme shader's pipeline for one render pass.
struct Pipeline {
   pass:       u64,
   generation: u64,
   handle:     u64,
}

/// The two textures a theme's `state` pass draws into in turn, each read
/// the frame after. A handle is 0 until made.
struct Feedback {
   generation:   u64,
   extent:       [u32; 2],
   images:       [u64; 2],
   memory:       [u64; 2],
   views:        [u64; 2],
   framebuffers: [u64; 2],
   pool:         u64,
   /// Set `i` reads `views[i]`.
   sets:         [u64; 2],
   /// The texture this frame's `state` draws into.
   next:         usize,
   frame:        u32,
   /// Whether its textures still wait to be cleared.
   fresh:        bool,
}

/// What one frame does with the buffer.
struct Turn {
   /// What `state` draws into, and its size.
   framebuffer: u64,
   extent:      [u32; 2],
   /// The set `state` reads the frame before through.
   previous:    u64,
   /// The set the window pass reads what `state` drew through.
   current:     u64,
   frame:       u32,
   /// The textures to clear first, on the buffer's first frame.
   clear:       Option<[u64; 2]>,
}

impl Feedback {
   /// This frame's turn, moving the buffer on a frame.
   fn turn(&mut self) -> Turn {
      let at = self.next;
      let turn = Turn {
         framebuffer: self.framebuffers[at],
         extent:      self.extent,
         previous:    self.sets[1 - at],
         current:     self.sets[at],
         frame:       self.frame,
         clear:       self.fresh.then_some(self.images),
      };
      self.next = 1 - at;
      self.frame = self.frame.saturating_add(1);
      self.fresh = false;
      turn
   }

   /// Destroys what was made of it.
   ///
   /// # Safety
   ///
   /// `device` made it with `next`, and nothing draws with it anymore.
   unsafe fn destroy(&self, device: Handle, next: &Next) {
      let destroy = |f: Option<DestroyFn>, handles: &[u64]| {
         for &handle in handles.iter().filter(|&&handle| handle != 0) {
            if let Some(f) = f {
               // SAFETY: forwarded from the caller.
               unsafe { f(device, handle, std::ptr::null()) };
            }
         }
      };
      // Freeing the pool frees its sets.
      destroy(next.destroy_pool, &[self.pool]);
      destroy(next.destroy_framebuffer, &self.framebuffers);
      destroy(next.destroy_image_view, &self.views);
      destroy(next.destroy_image, &self.images);
      destroy(next.free_memory, &self.memory);
   }
}

/// The theme's picture on the GPU, and the host copy uploading it. A handle
/// is 0 until made.
struct Shown {
   generation: u64,
   image:      u64,
   memory:     u64,
   view:       u64,
   /// The set a window pass reads it through when the shader has no `state`
   /// pass.
   pool:       u64,
   set:        u64,
   /// The buffer the upload copies from and its memory, freed some frames
   /// after.
   staging:    [u64; 2],
   /// The window draw that recorded the upload.
   made:       u64,
}

impl Shown {
   /// Destroys the host copy.
   ///
   /// # Safety
   ///
   /// `device` made it with `next`, and no frame still to run copies from
   /// it.
   unsafe fn drop_staging(&mut self, device: Handle, next: &Next) {
      let [buffer, memory] = std::mem::take(&mut self.staging);
      // SAFETY: forwarded from the caller.
      unsafe {
         if buffer != 0
            && let Some(destroy) = next.destroy_buffer
         {
            destroy(device, buffer, std::ptr::null());
         }
         if memory != 0
            && let Some(free) = next.free_memory
         {
            free(device, memory, std::ptr::null());
         }
      }
   }

   /// Destroys what was made of it.
   ///
   /// # Safety
   ///
   /// `device` made it with `next`, and nothing draws with it anymore.
   unsafe fn destroy(&mut self, device: Handle, next: &Next) {
      let made = [
         (next.destroy_pool, self.pool),
         (next.destroy_image_view, self.view),
         (next.destroy_image, self.image),
         (next.free_memory, self.memory),
      ];
      // SAFETY: forwarded from the caller. Freeing the pool frees its set.
      unsafe {
         for (destroy, handle) in made {
            if handle != 0
               && let Some(destroy) = destroy
            {
               destroy(device, handle, std::ptr::null());
            }
         }
         self.drop_staging(device, next);
      }
   }
}

/// The uniform buffer shaders read `sunbird.param` from, at binding 0 of
/// [`SPIRV_PARAM_SET`], and the set reading it. A handle is 0 until made.
#[derive(Clone, Copy, Default)]
struct Params {
   set_layout: u64,
   pool:       u64,
   set:        u64,
   buffer:     u64,
   memory:     u64,
}

impl Params {
   /// Destroys what was made of it.
   ///
   /// # Safety
   ///
   /// `device` made it with `next`, and nothing draws with it anymore.
   unsafe fn destroy(&self, device: Handle, next: &Next) {
      let made = [
         (next.destroy_pool, self.pool),
         (next.destroy_set_layout, self.set_layout),
         (next.destroy_buffer, self.buffer),
         (next.free_memory, self.memory),
      ];
      // SAFETY: forwarded from the caller. Freeing the pool frees its set.
      unsafe {
         for (destroy, handle) in made {
            if handle != 0
               && let Some(destroy) = destroy
            {
               destroy(device, handle, std::ptr::null());
            }
         }
      }
   }
}

struct Instance {
   key:     usize,
   handle:  usize,
   gipa:    GipaFn,
   destroy: Option<DestroyInstanceFn>,
}

struct Device {
   key:          usize,
   handle:       usize,
   gdpa:         GipaFn,
   next:         Next,
   passes:       Vec<(u64, WindowPass)>,
   swapchains:   Vec<Swapchain>,
   /// Swapchain images, with their swapchain.
   images:       Vec<(u64, u64)>,
   /// Views of swapchain images, with their swapchain.
   views:        Vec<(u64, u64)>,
   /// Framebuffers made with a view of a swapchain image, with all their
   /// views.
   framebuffers: Vec<(u64, Vec<u64>)>,
   /// The pipeline layout every background shares, 0 until one is built.
   layout:       u64,
   /// Its descriptor set layout, which holds the buffer `state` draws.
   set_layout:   u64,
   /// Where shaders read `sunbird.param` from, made with the layouts.
   params:       Params,
   /// The render pass `state` draws in, 0 until one draws.
   state_pass:   u64,
   /// The memory types of device-local heaps, as a bitmask.
   local_memory: u32,
   /// The memory types the host writes to and the device sees those writes
   /// in without a flush, as a bitmask.
   host_memory:  u32,
   pipelines:    Vec<Pipeline>,
   /// Pipelines no longer drawn with, and the window draw they stopped at.
   retired:      Vec<(u64, u64)>,
   /// The buffer of the theme drawing, when it has a `state` pass.
   feedback:     Option<Feedback>,
   /// Buffers no longer drawn into, and the window draw they stopped at.
   old_buffers:  Vec<(Feedback, u64)>,
   /// The picture of the theme drawing, when its shader reads one.
   picture:      Option<Shown>,
   /// Pictures no longer drawn with, and the window draw they stopped at.
   old_pictures: Vec<(Shown, u64)>,
}

impl Device {
   /// The main window's swapchain: popups have smaller ones.
   fn largest(&self) -> Option<&Swapchain> {
      self
         .swapchains
         .iter()
         .max_by_key(|known| u64::from(known.extent[0]) * u64::from(known.extent[1]))
   }

   /// What `begin` draws into, and whether that is the main window. Its
   /// views are `imageless` when its framebuffer is imageless.
   fn classify(&self, begin: &RenderPassBeginInfo, imageless: Option<&[u64]>) -> Begun {
      let shape = self
         .passes
         .iter()
         .find(|(pass, _)| *pass == begin.render_pass)
         .map(|(_, shape)| *shape);
      let views = imageless.or_else(|| {
         self
            .framebuffers
            .iter()
            .find(|(framebuffer, _)| *framebuffer == begin.framebuffer)
            .map(|(_, views)| views.as_slice())
      });
      let presents = shape
         .zip(views)
         .and_then(|(shape, views)| views.get(shape.color as usize))
         .and_then(|view| self.views.iter().find(|(known, _)| known == view))
         .and_then(|(_, swapchain)| {
            self
               .swapchains
               .iter()
               .find(|known| known.handle == *swapchain)
         });
      let largest = self.largest();
      let window = match (shape, presents) {
         (Some(_), Some(presents)) => {
            largest.is_some_and(|largest| largest.extent == presents.extent)
         },
         // No swapchain image went through the layer: a pass clearing the
         // whole of the largest swapchain is the best guess.
         (Some(shape), None) if self.images.is_empty() => {
            shape.load_op == ATTACHMENT_LOAD_OP_CLEAR
               && largest.is_some_and(|largest| {
                  let [width, height] = largest.extent;
                  begin.area
                     == Rect {
                        x: 0,
                        y: 0,
                        width,
                        height,
                     }
               })
         },
         _ => false,
      };
      let surface = presents
         .or_else(|| largest.filter(|_| window))
         .map_or(0, |known| known.surface);
      Begun {
         shape,
         swapchain: presents.map(|known| known.extent),
         surface,
         window,
      }
   }

   /// Moves the pipelines `keep` refuses to the retired list.
   fn retire(&mut self, frame: u64, keep: impl Fn(&Pipeline) -> bool) {
      let (kept, retired) = std::mem::take(&mut self.pipelines)
         .into_iter()
         .partition(keep);
      self.pipelines = kept;
      self
         .retired
         .extend(retired.into_iter().map(|old: Pipeline| (old.handle, frame)));
   }

   /// Moves the buffer to the retired list.
   fn retire_feedback(&mut self, frame: u64) {
      if let Some(old) = self.feedback.take() {
         self.old_buffers.push((old, frame));
      }
   }

   /// Moves the picture to the retired list.
   fn retire_picture(&mut self, frame: u64) {
      if let Some(old) = self.picture.take() {
         self.old_pictures.push((old, frame));
      }
   }
}

static INSTANCES: Mutex<Vec<Instance>> = Mutex::new(Vec::new());
static DEVICES: Mutex<Vec<Device>> = Mutex::new(Vec::new());
/// Every `VkSurfaceKHR`, with the window it shows.
static SURFACES: Mutex<Vec<(u64, Window)>> = Mutex::new(Vec::new());
/// Whether Sunbird started the layer in this process.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Whether the Vulkan loader took the layer.
static LOADED: AtomicBool = AtomicBool::new(false);
/// Outer window draws so far, which time retired pipelines.
static FRAMES: AtomicU64 = AtomicU64::new(0);
static MISSED: AtomicUsize = AtomicUsize::new(0);
static TOLD_MISSED: AtomicBool = AtomicBool::new(false);
static TOLD_FOUND: AtomicBool = AtomicBool::new(false);
static LOGGED: AtomicUsize = AtomicUsize::new(0);
static NOTED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
   /// Whether a GPUI window draw on this thread still waits for its pass.
   static ARMED: Cell<bool> = const { Cell::new(false) };
   /// Whether an armed draw began a pass into another swapchain than the
   /// window's, so it drew a popout and missed nothing.
   static ELSEWHERE: Cell<bool> = const { Cell::new(false) };
   /// The viewport and scissor an armed draw last set, with the command
   /// buffer: what wgpu set for the window pass, which `state` changes.
   static VIEWPORT: Cell<Option<(usize, Viewport)>> = const { Cell::new(None) };
   static SCISSOR: Cell<Option<(usize, Rect)>> = const { Cell::new(None) };
}

fn instances() -> MutexGuard<'static, Vec<Instance>> {
   INSTANCES.lock().unwrap_or_else(PoisonError::into_inner)
}

fn devices() -> MutexGuard<'static, Vec<Device>> {
   DEVICES.lock().unwrap_or_else(PoisonError::into_inner)
}

fn surfaces() -> MutexGuard<'static, Vec<(u64, Window)>> {
   SURFACES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Discord's main window: the one the largest swapchain shows.
pub fn main_window() -> Option<Window> {
   let surface = devices()
      .iter()
      .filter_map(Device::largest)
      .max_by_key(|known| u64::from(known.extent[0]) * u64::from(known.extent[1]))
      .map(|known| known.surface)?;
   window_of(surface)
}

/// The window `surface` shows.
fn window_of(surface: u64) -> Option<Window> {
   surfaces()
      .iter()
      .find(|(known, _)| *known == surface && surface != 0)
      .map(|(_, window)| *window)
}

/// The loader's dispatch table pointer, which a device shares with its
/// command buffers and an instance with its physical devices.
///
/// # Safety
///
/// `handle` is a live dispatchable handle.
const unsafe fn key(handle: Handle) -> usize {
   // SAFETY: forwarded from the caller; dispatchable handles start with it.
   unsafe { handle.cast::<usize>().read() }
}

/// Runs `f` on the device `handle` belongs to.
///
/// # Safety
///
/// `handle` is a live device or command buffer.
unsafe fn with_device<T>(handle: Handle, f: impl FnOnce(&mut Device) -> T) -> Option<T> {
   // SAFETY: forwarded from the caller.
   let key = unsafe { key(handle) };
   devices().iter_mut().find(|device| device.key == key).map(f)
}

/// Looks `name` up through `get` as `F`.
///
/// # Safety
///
/// `get` is a `vkGet*ProcAddr` that takes `handle`, and `F` is `name`'s
/// signature.
unsafe fn proc<F: Copy>(get: GipaFn, handle: Handle, name: &CStr) -> Option<F> {
   const { assert!(size_of::<F>() == size_of::<VoidFn>()) };
   // SAFETY: forwarded from the caller.
   let found = unsafe { get(handle, name.as_ptr()) }?;
   // SAFETY: forwarded from the caller.
   Some(unsafe { std::mem::transmute_copy::<VoidFn, F>(&found) })
}

fn erase(f: *const ()) -> VoidFn {
   // SAFETY: `f` is one of this layer's entry points, which the loader calls
   // through the signature of the name it asked for.
   unsafe { std::mem::transmute::<*const (), VoidFn>(f) }
}

/// Writes the layer's manifest and names it in the environment the Vulkan
/// loader reads, unless `SUNBIRD_VULKAN_LAYER=0`.
///
/// # Safety
///
/// No other thread reads or writes the environment during registration.
pub unsafe fn register(home: &Path) {
   if std::env::var_os("SUNBIRD_VULKAN_LAYER").is_some_and(|value| value == "0") {
      info!("theme shader: SUNBIRD_VULKAN_LAYER=0, backgrounds draw nothing");
      return;
   }
   let Some(library) = library_path() else {
      warn!("theme shader: this library's path is unknown, backgrounds draw nothing");
      return;
   };
   let Some(library) = library.to_str() else {
      warn!(
         "theme shader: {} isn't UTF-8, backgrounds draw nothing",
         library.display()
      );
      return;
   };
   let manifest = serde_json::json!({
      "file_format_version": "1.1.2",
      "layer": {
         "name": LAYER_NAME,
         "type": "GLOBAL",
         "library_path": library,
         "api_version": "1.3.0",
         "implementation_version": "1",
         "description": "Sunbird theme background shaders",
         "functions": { "vkNegotiateLoaderLayerInterfaceVersion": NEGOTIATE },
      },
   });
   let dir = home.join("vulkan");
   let written = std::fs::create_dir_all(&dir)
      .and_then(|()| std::fs::write(dir.join(MANIFEST), manifest.to_string()));
   if let Err(err) = written {
      warn!(
         "theme shader: writing {}: {err}, backgrounds draw nothing",
         dir.display()
      );
      return;
   }
   // SAFETY: forwarded from the caller.
   unsafe {
      add_to_env("VK_ADD_LAYER_PATH", dir.as_os_str());
      add_to_env("VK_INSTANCE_LAYERS", OsStr::new(LAYER_NAME));
   }
}

/// Appends `value` to the `:`-separated list in `name` unless it is there.
///
/// # Safety
///
/// As [`register`].
unsafe fn add_to_env(name: &str, value: &OsStr) {
   let joined = match std::env::var_os(name) {
      Some(old)
         if old
            .as_bytes()
            .split(|&byte| byte == b':')
            .any(|item| item == value.as_bytes()) =>
      {
         return;
      },
      Some(mut old) if !old.is_empty() => {
         old.push(":");
         old.push(value);
         old
      },
      _ => value.to_owned(),
   };
   // SAFETY: forwarded from the caller.
   unsafe { std::env::set_var(name, joined) };
}

/// The file this library was loaded from.
fn library_path() -> Option<PathBuf> {
   let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
   let here = (sunbird_vk_negotiate_layer as *const ()).cast::<c_void>();
   // SAFETY: `here` is an address in this library and `info` is writable.
   if unsafe { libc::dladdr(here, info.as_mut_ptr()) } == 0 {
      return None;
   }
   // SAFETY: `dladdr` filled `info` when it returned nonzero.
   let info = unsafe { info.assume_init() };
   if info.dli_fname.is_null() {
      return None;
   }
   // SAFETY: `dli_fname` is a NUL-terminated path owned by the dynamic
   // linker.
   let name = unsafe { CStr::from_ptr(info.dli_fname) };
   std::fs::canonicalize(OsStr::from_bytes(name.to_bytes())).ok()
}

/// Enables the layer in this process. Children inheriting the Vulkan environment
/// skip negotiation unless Sunbird starts the plugin there too.
pub fn enable() {
   ENABLED.store(true, Ordering::Release);
}

/// The loader's handshake with the layer, named in its manifest.
///
/// # Safety
///
/// Only the Vulkan loader calls this, with a live `VkNegotiateLayerInterface`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn sunbird_vk_negotiate_layer(
   interface: *mut NegotiateLayerInterface,
) -> i32 {
   const INTERFACE_STRUCT: u32 = 1;
   const VERSION: u32 = 2;
   if !ENABLED.load(Ordering::Acquire) {
      return ERROR_INITIALIZATION_FAILED;
   }
   // SAFETY: forwarded from the caller.
   let Some(interface) = (unsafe { interface.as_mut() }) else {
      return ERROR_INITIALIZATION_FAILED;
   };
   if interface.s_type != INTERFACE_STRUCT || interface.version < VERSION {
      warn!(
         "theme shader: the Vulkan loader speaks layer interface {}, backgrounds draw nothing",
         interface.version
      );
      return ERROR_INITIALIZATION_FAILED;
   }
   interface.version = VERSION;
   // SAFETY: both have `PFN_vkGet*ProcAddr`'s signature.
   unsafe {
      interface.get_instance_proc = Some(std::mem::transmute::<*const (), GipaFn>(
         get_instance_proc_addr as *const (),
      ));
      interface.get_device_proc = Some(std::mem::transmute::<*const (), GipaFn>(
         get_device_proc_addr as *const (),
      ));
   }
   interface.get_physical_device = std::ptr::null();
   LOADED.store(true, Ordering::Release);
   info!("theme shader: the Vulkan layer is loaded");
   SUCCESS
}

/// This layer's instance-level entry points.
fn instance_intercept(name: &CStr) -> Option<VoidFn> {
   let f = match name.to_bytes() {
      b"vkGetInstanceProcAddr" => get_instance_proc_addr as *const (),
      b"vkGetDeviceProcAddr" => get_device_proc_addr as *const (),
      b"vkCreateInstance" => create_instance as *const (),
      b"vkDestroyInstance" => destroy_instance as *const (),
      b"vkCreateDevice" => create_device as *const (),
      _ => return None,
   };
   Some(erase(f))
}

/// This layer's surface entry points, which note the window each surface
/// shows, for the pointer over it.
fn surface_intercept(name: &CStr) -> Option<VoidFn> {
   let f = match name.to_bytes() {
      b"vkCreateWaylandSurfaceKHR" => create_wayland_surface as *const (),
      b"vkCreateXcbSurfaceKHR" => create_xcb_surface as *const (),
      b"vkCreateXlibSurfaceKHR" => create_xlib_surface as *const (),
      b"vkDestroySurfaceKHR" => destroy_surface as *const (),
      _ => return None,
   };
   Some(erase(f))
}

/// This layer's device-level entry points.
fn device_intercept(name: &CStr) -> Option<VoidFn> {
   let f = match name.to_bytes() {
      b"vkDestroyDevice" => destroy_device as *const (),
      b"vkCreateRenderPass" => create_render_pass as *const (),
      b"vkDestroyRenderPass" => destroy_render_pass as *const (),
      b"vkCreateSwapchainKHR" => create_swapchain as *const (),
      b"vkDestroySwapchainKHR" => destroy_swapchain as *const (),
      b"vkGetSwapchainImagesKHR" => get_swapchain_images as *const (),
      b"vkCreateImageView" => create_image_view as *const (),
      b"vkDestroyImageView" => destroy_image_view as *const (),
      b"vkCreateFramebuffer" => create_framebuffer as *const (),
      b"vkDestroyFramebuffer" => destroy_framebuffer as *const (),
      b"vkCmdBeginRenderPass" => begin_render_pass as *const (),
      b"vkCmdSetViewport" => set_viewport as *const (),
      b"vkCmdSetScissor" => set_scissor as *const (),
      _ => return None,
   };
   Some(erase(f))
}

unsafe extern "system" fn get_instance_proc_addr(
   instance: Handle,
   name: *const c_char,
) -> Option<VoidFn> {
   // SAFETY: the loader passes a NUL-terminated name.
   let name = unsafe { CStr::from_ptr(name) };
   if let Some(ours) = instance_intercept(name) {
      return Some(ours);
   }
   if instance.is_null() {
      return None;
   }
   // SAFETY: a non-null instance handle the loader passes is live.
   let key = unsafe { key(instance) };
   let gipa = instances()
      .iter()
      .find(|known| known.key == key)
      .map(|known| known.gipa)?;
   // SAFETY: the next layer's own entry point, given its own instance.
   let theirs = unsafe { gipa(instance, name.as_ptr()) }?;
   // Device and surface calls asked through the instance are ours only where
   // the driver has them.
   Some(
      device_intercept(name)
         .or_else(|| surface_intercept(name))
         .unwrap_or(theirs),
   )
}

unsafe extern "system" fn get_device_proc_addr(
   device: Handle,
   name: *const c_char,
) -> Option<VoidFn> {
   // SAFETY: the loader passes a NUL-terminated name.
   let name = unsafe { CStr::from_ptr(name) };
   if name == c"vkGetDeviceProcAddr" {
      return Some(erase(get_device_proc_addr as *const ()));
   }
   // SAFETY: the loader passes a live device.
   let gdpa = unsafe { with_device(device, |known| known.gdpa) }?;
   // SAFETY: the next layer's own entry point, given its own device.
   let theirs = unsafe { gdpa(device, name.as_ptr()) }?;
   Some(device_intercept(name).unwrap_or(theirs))
}

/// The loader's link to the next layer in `info`'s chain, of `s_type`.
///
/// # Safety
///
/// `info` is a live create info struct handed to this layer.
unsafe fn layer_link<Link>(
   info: *const Chained,
   s_type: u32,
) -> Option<&'static mut LayerCreateInfo<Link>> {
   // SAFETY: forwarded from the caller; chains end in null.
   let mut at = unsafe { info.as_ref() }?.next;
   // SAFETY: as above, every struct in the chain starts with `Chained`.
   while let Some(chained) = unsafe { at.as_ref() } {
      if chained.s_type == s_type {
         let candidate = at.cast::<LayerCreateInfo<Link>>().cast_mut();
         // SAFETY: an `s_type` of a loader create info means its layout;
         // layers move its link along by protocol.
         let candidate = unsafe { &mut *candidate };
         if candidate.function == LAYER_LINK_INFO {
            return Some(candidate);
         }
      }
      at = chained.next;
   }
   None
}

unsafe extern "system" fn create_instance(
   info: *const Chained,
   allocator: *const c_void,
   instance: *mut Handle,
) -> i32 {
   // SAFETY: the loader passes its live create info.
   let Some(chain) = (unsafe { layer_link::<InstanceLink>(info, ty::LOADER_INSTANCE_CREATE_INFO) })
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: the loader's link is live through the call.
   let Some(link) = (unsafe { chain.link.as_ref() }) else {
      return ERROR_INITIALIZATION_FAILED;
   };
   let Some(gipa) = link.get_instance_proc else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // The next layer reads its own link.
   chain.link = link.next;
   // SAFETY: the next layer's `vkGetInstanceProcAddr` takes a null instance
   // for `vkCreateInstance`.
   let create =
      unsafe { proc::<CreateInstanceFn>(gipa, std::ptr::null_mut(), c"vkCreateInstance") };
   let Some(create) = create else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { create(info, allocator, instance) };
   if result != SUCCESS {
      return result;
   }
   // SAFETY: a successful create wrote a live instance.
   let handle = unsafe { *instance };
   // SAFETY: `gipa` takes the instance it created.
   let destroy = unsafe { proc::<DestroyInstanceFn>(gipa, handle, c"vkDestroyInstance") };
   instances().push(Instance {
      // SAFETY: as above.
      key: unsafe { key(handle) },
      handle: handle.addr(),
      gipa,
      destroy,
   });
   result
}

unsafe extern "system" fn destroy_instance(instance: Handle, allocator: *const c_void) {
   if instance.is_null() {
      return;
   }
   // SAFETY: a non-null instance being destroyed is still live.
   let key = unsafe { key(instance) };
   let mut instances = instances();
   let removed = instances
      .iter()
      .position(|known| known.key == key)
      .map(|at| instances.swap_remove(at));
   drop(instances);
   if let Some(destroy) = removed.and_then(|known| known.destroy) {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { destroy(instance, allocator) };
   }
}

unsafe extern "system" fn create_device(
   physical: Handle,
   info: *const Chained,
   allocator: *const c_void,
   device: *mut Handle,
) -> i32 {
   // SAFETY: the loader passes its live create info.
   let Some(chain) = (unsafe { layer_link::<DeviceLink>(info, ty::LOADER_DEVICE_CREATE_INFO) })
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: the loader's link is live through the call.
   let Some(link) = (unsafe { chain.link.as_ref() }) else {
      return ERROR_INITIALIZATION_FAILED;
   };
   let (Some(instance_proc), Some(device_proc)) = (link.get_instance_proc, link.get_device_proc)
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   chain.link = link.next;
   // A physical device shares its instance's dispatch key.
   // SAFETY: the loader passes a live physical device.
   let physical_key = unsafe { key(physical) };
   let instance = {
      let instances = instances();
      instances
         .iter()
         .find(|known| known.key == physical_key)
         .or_else(|| instances.first().filter(|_| instances.len() == 1))
         .map_or(std::ptr::null_mut(), |known| {
            std::ptr::with_exposed_provenance_mut(known.handle)
         })
   };
   // SAFETY: the next layer's `vkGetInstanceProcAddr`, given its instance.
   let create = unsafe { proc::<CreateDeviceFn>(instance_proc, instance, c"vkCreateDevice") };
   let Some(create) = create else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { create(physical, info, allocator, device) };
   if result != SUCCESS {
      return result;
   }
   // SAFETY: a successful create wrote a live device.
   let handle = unsafe { *device };
   // SAFETY: `device_proc` takes the device it created.
   let next = unsafe { Next::load(device_proc, handle) };
   // SAFETY: `instance_proc` takes `instance`, live or null, and `physical`
   // is its own.
   let [local_memory, host_memory] = unsafe { memory_kinds(instance_proc, instance, physical) };
   devices().push(Device {
      // SAFETY: as above.
      key: unsafe { key(handle) },
      handle: handle.addr(),
      gdpa: device_proc,
      next,
      passes: Vec::new(),
      swapchains: Vec::new(),
      images: Vec::new(),
      views: Vec::new(),
      framebuffers: Vec::new(),
      layout: 0,
      set_layout: 0,
      params: Params::default(),
      state_pass: 0,
      local_memory,
      host_memory,
      pipelines: Vec::new(),
      retired: Vec::new(),
      feedback: None,
      old_buffers: Vec::new(),
      picture: None,
      old_pictures: Vec::new(),
   });
   result
}

/// The memory types of `physical` that are device-local, then those the
/// host writes to coherently, each as a bitmask, 0 when unknown.
///
/// # Safety
///
/// `gipa` takes `instance`, which is null or live and owns `physical`.
unsafe fn memory_kinds(gipa: GipaFn, instance: Handle, physical: Handle) -> [u32; 2] {
   const HOST: u32 = MEMORY_PROPERTY_HOST_VISIBLE | MEMORY_PROPERTY_HOST_COHERENT;
   if instance.is_null() {
      return [0; 2];
   }
   // SAFETY: forwarded from the caller.
   let get =
      unsafe { proc::<MemoryPropertiesFn>(gipa, instance, c"vkGetPhysicalDeviceMemoryProperties") };
   let Some(get) = get else {
      return [0; 2];
   };
   let mut properties = MemoryProperties {
      type_count: 0,
      types:      [MemoryType { flags: 0, heap: 0 }; 32],
      heap_count: 0,
      heaps:      [MemoryHeap { size: 0, flags: 0 }; 16],
   };
   // SAFETY: forwarded from the caller; `properties` is writable.
   unsafe { get(physical, &raw mut properties) };
   let kinds = properties
      .types
      .iter()
      .take(properties.type_count as usize)
      .enumerate();
   kinds.fold([0; 2], |[local, host], (at, kind)| {
      [
         local | (u32::from(kind.flags & MEMORY_PROPERTY_DEVICE_LOCAL != 0) << at),
         host | (u32::from(kind.flags & HOST == HOST) << at),
      ]
   })
}

unsafe extern "system" fn destroy_device(device: Handle, allocator: *const c_void) {
   if device.is_null() {
      return;
   }
   // SAFETY: a non-null device being destroyed is still live.
   let key = unsafe { key(device) };
   let mut devices = devices();
   let removed = devices
      .iter()
      .position(|known| known.key == key)
      .map(|at| devices.swap_remove(at));
   drop(devices);
   let Some(mut known) = removed else {
      return;
   };
   // The app waited for the device to idle, so nothing still draws with
   // what the layer made.
   let next = known.next;
   if let Some(destroy) = next.destroy_pipeline {
      let pipelines = known.pipelines.iter().map(|live| live.handle);
      for pipeline in pipelines.chain(known.retired.iter().map(|(pipeline, _)| *pipeline)) {
         // SAFETY: the layer created `pipeline` on `device`.
         unsafe { destroy(device, pipeline, std::ptr::null()) };
      }
   }
   let buffers = known.old_buffers.iter().map(|(buffer, _)| buffer);
   for buffer in buffers.chain(known.feedback.as_ref()) {
      // SAFETY: as above.
      unsafe { buffer.destroy(device, &next) };
   }
   let pictures = known.old_pictures.iter_mut().map(|(picture, _)| picture);
   for picture in pictures.chain(known.picture.as_mut()) {
      // SAFETY: as above.
      unsafe { picture.destroy(device, &next) };
   }
   // SAFETY: as above.
   unsafe { known.params.destroy(device, &next) };
   let made = [
      (next.destroy_pipeline_layout, known.layout),
      (next.destroy_set_layout, known.set_layout),
      (next.destroy_render_pass, known.state_pass),
   ];
   for (destroy, handle) in made {
      if handle != 0
         && let Some(destroy) = destroy
      {
         // SAFETY: as above.
         unsafe { destroy(device, handle, std::ptr::null()) };
      }
   }
   if let Some(destroy) = next.destroy_device {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { destroy(device, allocator) };
   }
}

/// The shape of a pass the background can draw into: one subpass with one
/// color attachment, with a depth attachment or not.
///
/// # Safety
///
/// `info` describes a render pass that was just created, so its arrays are
/// live.
const unsafe fn window_pass_shape(info: &RenderPassCreateInfo) -> Option<WindowPass> {
   if info.subpass_count != 1 || info.subpasses.is_null() || info.attachments.is_null() {
      return None;
   }
   // SAFETY: forwarded from the caller.
   let subpass = unsafe { &*info.subpasses };
   if subpass.color_count != 1 || subpass.colors.is_null() {
      return None;
   }
   // SAFETY: as above, with one color attachment.
   let color = unsafe { (*subpass.colors).attachment };
   // Also refuses `VK_ATTACHMENT_UNUSED`.
   if color >= info.attachment_count {
      return None;
   }
   // SAFETY: `color` indexes the pass's attachments.
   let attachment = unsafe { &*info.attachments.add(color as usize) };
   Some(WindowPass {
      color,
      samples: attachment.samples,
      format: attachment.format,
      load_op: attachment.load_op,
   })
}

unsafe extern "system" fn create_render_pass(
   device: Handle,
   info: *const RenderPassCreateInfo,
   allocator: *const c_void,
   pass: *mut u64,
) -> i32 {
   // SAFETY: the app passes a live device.
   let Some(Some(create)) = (unsafe { with_device(device, |known| known.next.create_render_pass) })
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { create(device, info, allocator, pass) };
   if result != SUCCESS {
      return result;
   }
   // SAFETY: the create info outlives the call, and a successful create
   // wrote the pass.
   let (shape, pass) = unsafe {
      (
         info.as_ref().and_then(|info| window_pass_shape(info)),
         *pass,
      )
   };
   if LOGGED.fetch_add(1, Ordering::Relaxed) < LOGGED_PASSES {
      // SAFETY: as above.
      let attachments = unsafe { info.as_ref() }.map_or(0, |info| info.attachment_count);
      info!("theme shader: render pass {pass:#x}, {attachments} attachments, color {shape:?}");
   }
   if let Some(shape) = shape {
      // SAFETY: as above.
      unsafe { with_device(device, |known| known.passes.push((pass, shape))) };
   }
   result
}

unsafe extern "system" fn destroy_render_pass(device: Handle, pass: u64, allocator: *const c_void) {
   let frame = FRAMES.load(Ordering::Relaxed);
   // SAFETY: the app passes a live device.
   let destroy = unsafe {
      with_device(device, |known| {
         known.passes.retain(|(known_pass, _)| *known_pass != pass);
         // A pipeline outlives its pass, but nothing draws with it anymore.
         known.retire(frame, |live| live.pass != pass);
         known.next.destroy_render_pass
      })
   };
   if let Some(Some(destroy)) = destroy {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { destroy(device, pass, allocator) };
   }
}

unsafe extern "system" fn create_swapchain(
   device: Handle,
   info: *const SwapchainCreateInfo,
   allocator: *const c_void,
   swapchain: *mut u64,
) -> i32 {
   // SAFETY: the app passes a live device.
   let Some(Some(create)) = (unsafe { with_device(device, |known| known.next.create_swapchain) })
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { create(device, info, allocator, swapchain) };
   if result != SUCCESS {
      return result;
   }
   // SAFETY: the create info outlives the call, and a successful create
   // wrote the swapchain.
   let (created, handle) = unsafe {
      (
         info
            .as_ref()
            .map(|info| ([info.width, info.height], info.surface)),
         *swapchain,
      )
   };
   if let Some((extent, surface)) = created {
      let swapchain = Swapchain {
         handle,
         extent,
         surface,
      };
      // SAFETY: as above.
      unsafe { with_device(device, |known| known.swapchains.push(swapchain)) };
   }
   result
}

unsafe extern "system" fn destroy_swapchain(
   device: Handle,
   swapchain: u64,
   allocator: *const c_void,
) {
   // SAFETY: the app passes a live device.
   let destroy = unsafe {
      with_device(device, |known| {
         known.swapchains.retain(|known| known.handle != swapchain);
         known.images.retain(|(_, of)| *of != swapchain);
         known.views.retain(|(_, of)| *of != swapchain);
         known.next.destroy_swapchain
      })
   };
   if let Some(Some(destroy)) = destroy {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { destroy(device, swapchain, allocator) };
   }
}

/// The next layer's `name` for `instance`, as `F`.
///
/// # Safety
///
/// `instance` is live and `F` is `name`'s signature.
unsafe fn instance_proc<F: Copy>(instance: Handle, name: &CStr) -> Option<F> {
   // SAFETY: forwarded from the caller.
   let key = unsafe { key(instance) };
   let gipa = instances()
      .iter()
      .find(|known| known.key == key)
      .map(|known| known.gipa)?;
   // SAFETY: the next layer's own entry point, given its own instance.
   unsafe { proc::<F>(gipa, instance, name) }
}

/// Creates a surface through the next layer's `name`, noting the window
/// `window` reads from its create info.
///
/// # Safety
///
/// The arguments are the app's, for `name`, which takes `Info`.
unsafe fn create_surface<Info>(
   name: &CStr,
   instance: Handle,
   info: *const Info,
   allocator: *const c_void,
   surface: *mut u64,
   window: impl FnOnce(&Info) -> Window,
) -> i32 {
   // SAFETY: forwarded from the caller.
   let Some(create) = (unsafe { instance_proc::<CreateFn<Info>>(instance, name) }) else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { create(instance, info, allocator, surface) };
   // SAFETY: the create info outlives the call.
   if let (SUCCESS, Some(info)) = (result, unsafe { info.as_ref() }) {
      // SAFETY: a successful create wrote the surface.
      let handle = unsafe { *surface };
      let window = window(info);
      surfaces().push((handle, window));
   }
   result
}

unsafe extern "system" fn create_wayland_surface(
   instance: Handle,
   info: *const WaylandSurfaceCreateInfo,
   allocator: *const c_void,
   surface: *mut u64,
) -> i32 {
   // SAFETY: the app's arguments.
   unsafe {
      create_surface(
         c"vkCreateWaylandSurfaceKHR",
         instance,
         info,
         allocator,
         surface,
         |info| {
            blur::note_display(info.display);
            Window::Wayland(info.surface.addr())
         },
      )
   }
}

unsafe extern "system" fn create_xcb_surface(
   instance: Handle,
   info: *const XcbSurfaceCreateInfo,
   allocator: *const c_void,
   surface: *mut u64,
) -> i32 {
   // SAFETY: the app's arguments.
   unsafe {
      create_surface(
         c"vkCreateXcbSurfaceKHR",
         instance,
         info,
         allocator,
         surface,
         |info| Window::X11(info.window),
      )
   }
}

unsafe extern "system" fn create_xlib_surface(
   instance: Handle,
   info: *const XlibSurfaceCreateInfo,
   allocator: *const c_void,
   surface: *mut u64,
) -> i32 {
   // SAFETY: the app's arguments.
   unsafe {
      create_surface(
         c"vkCreateXlibSurfaceKHR",
         instance,
         info,
         allocator,
         surface,
         // X11 resource ids have 29 bits.
         |info| Window::X11(u32::try_from(info.window).unwrap_or(0)),
      )
   }
}

unsafe extern "system" fn destroy_surface(
   instance: Handle,
   surface: u64,
   allocator: *const c_void,
) {
   let gone = {
      let mut known = surfaces();
      let gone = known
         .iter()
         .find(|(known, _)| *known == surface)
         .map(|&(_, window)| window);
      known.retain(|(known, _)| *known != surface);
      gone
   };
   // Its `wl_surface` still lives, so the blur behind it can still go.
   if let Some(Window::Wayland(surface)) = gone {
      blur::forget(surface);
   }
   // SAFETY: the app passes a live instance.
   if let Some(destroy) = unsafe { instance_proc::<DestroyFn>(instance, c"vkDestroySurfaceKHR") } {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { destroy(instance, surface, allocator) };
   }
}

unsafe extern "system" fn get_swapchain_images(
   device: Handle,
   swapchain: u64,
   count: *mut u32,
   images: *mut u64,
) -> i32 {
   // SAFETY: the app passes a live device.
   let Some(Some(get)) = (unsafe { with_device(device, |known| known.next.get_swapchain_images) })
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { get(device, swapchain, count, images) };
   if (result != SUCCESS && result != INCOMPLETE) || images.is_null() {
      return result;
   }
   // SAFETY: with an array to fill, the app passes its length in `count`,
   // which the call set to the images it wrote.
   let written = unsafe { std::slice::from_raw_parts(images, count.read() as usize) }.to_vec();
   // SAFETY: as above.
   unsafe {
      with_device(device, |known| {
         if result == SUCCESS {
            known.images.retain(|(_, of)| *of != swapchain);
         } else {
            // A partial list leaves out images the swapchain still has.
            known.images.retain(|(image, _)| !written.contains(image));
         }
         known
            .images
            .extend(written.iter().map(|image| (*image, swapchain)));
      });
   }
   result
}

unsafe extern "system" fn create_image_view(
   device: Handle,
   info: *const ImageViewCreateInfo,
   allocator: *const c_void,
   view: *mut u64,
) -> i32 {
   // SAFETY: the app passes a live device.
   let Some(Some(create)) = (unsafe { with_device(device, |known| known.next.create_image_view) })
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { create(device, info, allocator, view) };
   if result != SUCCESS {
      return result;
   }
   // SAFETY: the create info outlives the call, and a successful create
   // wrote the view.
   let (image, view) = unsafe { (info.as_ref().map(|info| info.image), *view) };
   if let Some(image) = image {
      // SAFETY: as above.
      unsafe {
         with_device(device, |known| {
            let swapchain = known
               .images
               .iter()
               .find(|(known_image, _)| *known_image == image)
               .map(|(_, swapchain)| *swapchain);
            if let Some(swapchain) = swapchain {
               known.views.push((view, swapchain));
            }
         });
      }
   }
   result
}

unsafe extern "system" fn destroy_image_view(device: Handle, view: u64, allocator: *const c_void) {
   // SAFETY: the app passes a live device.
   let destroy = unsafe {
      with_device(device, |known| {
         known.views.retain(|(known_view, _)| *known_view != view);
         known.next.destroy_image_view
      })
   };
   if let Some(Some(destroy)) = destroy {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { destroy(device, view, allocator) };
   }
}

unsafe extern "system" fn create_framebuffer(
   device: Handle,
   info: *const FramebufferCreateInfo,
   allocator: *const c_void,
   framebuffer: *mut u64,
) -> i32 {
   // SAFETY: the app passes a live device.
   let Some(Some(create)) = (unsafe { with_device(device, |known| known.next.create_framebuffer) })
   else {
      return ERROR_INITIALIZATION_FAILED;
   };
   // SAFETY: forwarding the caller's own arguments.
   let result = unsafe { create(device, info, allocator, framebuffer) };
   if result != SUCCESS {
      return result;
   }
   // SAFETY: the create info outlives the call.
   let info = unsafe { info.as_ref() };
   // An imageless framebuffer gets its views when a pass begins.
   let views = info
      .filter(|info| info.flags & FRAMEBUFFER_CREATE_IMAGELESS == 0 && !info.attachments.is_null())
      .map(|info| {
         // SAFETY: as above, with `attachment_count` views.
         unsafe { std::slice::from_raw_parts(info.attachments, info.attachment_count as usize) }
            .to_vec()
      });
   // SAFETY: a successful create wrote the framebuffer.
   let framebuffer = unsafe { *framebuffer };
   if let Some(views) = views {
      // SAFETY: as above.
      unsafe {
         with_device(device, |known| {
            let shows_swapchain = views
               .iter()
               .any(|view| known.views.iter().any(|(known_view, _)| known_view == view));
            if shows_swapchain {
               known.framebuffers.push((framebuffer, views));
            }
         });
      }
   }
   result
}

unsafe extern "system" fn destroy_framebuffer(
   device: Handle,
   framebuffer: u64,
   allocator: *const c_void,
) {
   // SAFETY: the app passes a live device.
   let destroy = unsafe {
      with_device(device, |known| {
         known
            .framebuffers
            .retain(|(known_framebuffer, _)| *known_framebuffer != framebuffer);
         known.next.destroy_framebuffer
      })
   };
   if let Some(Some(destroy)) = destroy {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { destroy(device, framebuffer, allocator) };
   }
}

/// The views an imageless framebuffer gets as `begin` starts its pass.
///
/// # Safety
///
/// `begin` is the app's live begin info, whose chain is live too.
const unsafe fn imageless_views(begin: &RenderPassBeginInfo) -> Option<&[u64]> {
   let mut at = begin.next.cast::<Chained>();
   // SAFETY: forwarded from the caller; chains end in null and every struct
   // in them starts with `Chained`.
   while let Some(chained) = unsafe { at.as_ref() } {
      if chained.s_type == ty::RENDER_PASS_ATTACHMENT_BEGIN_INFO {
         // SAFETY: that `sType` means this layout.
         let info = unsafe { &*at.cast::<AttachmentBeginInfo>() };
         if info.views.is_null() {
            return None;
         }
         // SAFETY: it holds `count` views.
         return Some(unsafe { std::slice::from_raw_parts(info.views, info.count as usize) });
      }
      at = chained.next;
   }
   None
}

/// Logs the first passes armed draws begin that aren't the window pass.
fn note(seen: &Begun, begin: &RenderPassBeginInfo) {
   if NOTED.fetch_add(1, Ordering::Relaxed) >= NOTED_PASSES {
      return;
   }
   let into = seen.swapchain.map_or_else(
      || "no swapchain image".to_owned(),
      |[width, height]| format!("a {width}x{height} swapchain image"),
   );
   info!(
      "theme shader: a window draw began render pass {:#x} over {}x{} into {into}: {:?}",
      begin.render_pass,
      begin.area.width,
      begin.area.height,
      seen.shape
   );
}

/// Begins the pass, and when it is the armed draw's window pass, clears it
/// opaque and draws the background first.
unsafe extern "system" fn begin_render_pass(
   cmd: Handle,
   begin: *const RenderPassBeginInfo,
   contents: u32,
) {
   // Only armed draws look for the window pass.
   // SAFETY: the app passes a live begin info.
   let armed = unsafe { begin.as_ref() }.filter(|_| ARMED.get());
   // SAFETY: as above, with its chain.
   let imageless = armed.and_then(|begin_info| unsafe { imageless_views(begin_info) });
   // SAFETY: the app passes a live command buffer.
   let found = unsafe {
      with_device(cmd, |known| {
         let seen = armed.map(|begin_info| known.classify(begin_info, imageless));
         (known.next.begin_render_pass, seen)
      })
   };
   let Some((Some(next), seen)) = found else {
      return;
   };
   let target = match (&seen, armed) {
      (Some(seen), Some(begin_info)) if !seen.window => {
         if seen.swapchain.is_some() {
            ELSEWHERE.set(true);
         }
         note(seen, begin_info);
         None
      },
      (Some(seen), Some(begin_info)) => seen.shape.map(|shape| (shape, begin_info)),
      _ => None,
   };
   let Some((pass, begin_info)) = target else {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { next(cmd, begin, contents) };
      return;
   };
   ARMED.set(false);
   MISSED.store(0, Ordering::Relaxed);
   let surface = seen.as_ref().map_or(0, |seen| seen.surface);
   if !TOLD_FOUND.swap(true, Ordering::Relaxed) {
      let into = seen.and_then(|seen| seen.swapchain).map_or_else(
         || "a guess".to_owned(),
         |[width, height]| format!("{width}x{height}"),
      );
      info!(
         "theme shader: found the window pass {:#x} into the main swapchain ({into}, {:?}):           {pass:?}",
         begin_info.render_pass,
         window_of(surface)
      );
   }
   let Some(job) = job() else {
      // SAFETY: as above.
      unsafe { next(cmd, begin, contents) };
      return;
   };
   crate::background::owns_clear();
   // An opaque clear in the theme's base color: all that shows when the
   // shader can't draw, and what it replaces when it can.
   let count = begin_info.clear_count as usize;
   let mut clears = if begin_info.clear_values.is_null() {
      Vec::new()
   } else {
      // SAFETY: the begin info holds `clear_count` clear values.
      unsafe { std::slice::from_raw_parts(begin_info.clear_values, count) }.to_vec()
   };
   if pass.load_op == ATTACHMENT_LOAD_OP_CLEAR
      && let Some(clear) = clears.get_mut(pass.color as usize)
   {
      *clear = job.fallback.map(f32::to_bits);
   }
   let ours = RenderPassBeginInfo {
      clear_values: if clears.is_empty() {
         begin_info.clear_values
      } else {
         clears.as_ptr()
      },
      ..*begin_info
   };
   // SAFETY: the caller's begin info with its clear values replaced, which
   // outlive the call.
   unsafe { begin_with_background(cmd, next, &ours, contents, pass, surface, &job) };
}

/// Records what the app set while armed, before calling down the chain.
unsafe extern "system" fn set_viewport(
   cmd: Handle,
   first: u32,
   count: u32,
   viewports: *const Viewport,
) {
   if ARMED.get() && first == 0 && count > 0 {
      // SAFETY: the app passes `count` viewports.
      if let Some(viewport) = unsafe { viewports.as_ref() } {
         VIEWPORT.set(Some((cmd.addr(), *viewport)));
      }
   }
   // SAFETY: the app passes a live command buffer.
   if let Some(Some(next)) = unsafe { with_device(cmd, |known| known.next.set_viewport) } {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { next(cmd, first, count, viewports) };
   }
}

/// Records what the app set while armed, before calling down the chain.
unsafe extern "system" fn set_scissor(cmd: Handle, first: u32, count: u32, scissors: *const Rect) {
   if ARMED.get() && first == 0 && count > 0 {
      // SAFETY: the app passes `count` scissors.
      if let Some(scissor) = unsafe { scissors.as_ref() } {
         SCISSOR.set(Some((cmd.addr(), *scissor)));
      }
   }
   // SAFETY: the app passes a live command buffer.
   if let Some(Some(next)) = unsafe { with_device(cmd, |known| known.next.set_scissor) } {
      // SAFETY: forwarding the caller's own arguments.
      unsafe { next(cmd, first, count, scissors) };
   }
}

/// Begins the window pass `begin` describes with `next` and draws the
/// background into it, after the shader's `state` pass when it has one.
///
/// # Safety
///
/// `cmd` is a live command buffer about to begin the window pass, shaped as
/// `pass`, and `begin`'s pointers outlive the call.
unsafe fn begin_with_background(
   cmd: Handle,
   next: BeginRenderPassFn,
   begin: &RenderPassBeginInfo,
   contents: u32,
   pass: WindowPass,
   surface: u64,
   job: &Job,
) {
   let ready = match &job.program {
      Program::Ready(bytecode) if contents == SUBPASS_CONTENTS_INLINE => Some(bytecode),
      _ => None,
   };
   let Some(bytecode) = ready else {
      // SAFETY: forwarded from the caller.
      unsafe { next(cmd, begin, contents) };
      return;
   };
   let mut uniforms = window_uniforms(begin.area, surface, job);
   let read = std::panic::catch_unwind(AssertUnwindSafe(|| {
      // SAFETY: forwarded from the caller; no pass is begun yet.
      unsafe { feed(cmd, begin.area, job, bytecode, &mut uniforms) }
   }))
   .unwrap_or_else(panicked);
   // SAFETY: forwarded from the caller.
   unsafe { next(cmd, begin, contents) };
   let drawn = read.and_then(|sets| {
      std::panic::catch_unwind(AssertUnwindSafe(|| {
         // SAFETY: `cmd` is recording the window pass it just began.
         unsafe {
            draw(
               cmd,
               pass,
               begin.render_pass,
               sets,
               &uniforms,
               job.generation,
               bytecode,
            )
         }
      }))
      .unwrap_or_else(panicked)
   });
   match drawn {
      Ok(()) => crate::present_again(main_window().is_none_or(|main| input::read(main).focused)),
      Err(err) => fail(job.generation, &err),
   }
}

fn panicked<T>(_: Box<dyn std::any::Any + Send>) -> Result<T, String> {
   Err("drawing panicked".to_owned())
}

/// What the shader reads for the window pass `area` covers.
#[expect(
   clippy::cast_precision_loss,
   reason = "render areas are far below 2^24 pixels wide"
)]
fn window_uniforms(area: Rect, surface: u64, job: &Job) -> Uniforms {
   let (width, height) = (area.width as f32, area.height as f32);
   let input = window_of(surface).map_or_else(Input::default, input::read);
   Uniforms {
      resolution: [width, height],
      mouse: input.mouse.unwrap_or([width / 2.0, height / 2.0]),
      mouse_down: f32::from(u8::from(input.down)),
      time: job.time,
      scale: input.scale,
      focused: f32::from(u8::from(input.focused)),
      discord: events::signals(),
      date: crate::clock::date(),
      audio: crate::audio::levels(),
      param: crate::params::block(),
      ..Uniforms::default()
   }
}

/// The descriptor sets a draw binds, when its shader reads them.
#[derive(Clone, Copy)]
struct Sets {
   /// Set 0: the buffer `state` draws and the picture.
   read:   Option<u64>,
   /// [`SPIRV_PARAM_SET`]: `sunbird.param`.
   params: Option<u64>,
}

/// Binds `sets` for draws with `layout` through `bind`.
///
/// # Safety
///
/// `cmd` is a live command buffer and `sets` and `layout` its device's own.
unsafe fn bind_sets(cmd: Handle, bind: BindSetsFn, layout: u64, sets: Sets) {
   for (index, set) in [(0, sets.read), (SPIRV_PARAM_SET, sets.params)] {
      if let Some(set) = set {
         // SAFETY: forwarded from the caller; `set` outlives the call.
         unsafe {
            bind(
               cmd,
               PIPELINE_BIND_POINT_GRAPHICS,
               layout,
               index,
               1,
               &raw const set,
               0,
               std::ptr::null(),
            );
         }
      }
   }
}

/// Draws the background into the pass `cmd` just began, reading the buffer,
/// the picture and the params through `sets`.
///
/// # Safety
///
/// `cmd` is a live command buffer recording `render_pass`, shaped as `pass`.
unsafe fn draw(
   cmd: Handle,
   pass: WindowPass,
   render_pass: u64,
   sets: Sets,
   uniforms: &Uniforms,
   generation: u64,
   bytecode: &Bytecode,
) -> Result<(), String> {
   // SAFETY: forwarded from the caller.
   let (pipeline, layout, next) =
      unsafe { pipeline(cmd, pass, render_pass, generation, bytecode, false) }?;
   let (Some(bind), Some(push), Some(draw)) = (next.bind_pipeline, next.push_constants, next.draw)
   else {
      return Err("the driver has no vkCmdDraw".to_owned());
   };
   // SAFETY: `cmd` is recording a pass the pipeline was built for, and the
   // uniforms and sets outlive the calls that read them. `sunbird` starts
   // the uniforms, `PUSH_SIZE` bytes of it before the params.
   unsafe {
      bind(cmd, PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      if let Some(bind) = next.bind_sets {
         bind_sets(cmd, bind, layout, sets);
      }
      push(
         cmd,
         layout,
         SHADER_STAGE_VERTEX | SHADER_STAGE_FRAGMENT,
         0,
         PUSH_SIZE,
         std::ptr::from_ref(uniforms).cast(),
      );
      draw(cmd, 3, 1, 0, 0);
   }
   Ok(())
}

/// Uploads the theme's picture on its first frame, records the params,
/// draws the shader's `state` pass into the buffer over `area` when it has
/// one, setting the frame it reads, and returns the descriptor sets the
/// window pass reads the buffer, the picture and the params through.
/// Without a `state` pass, retires the buffer.
///
/// # Safety
///
/// `cmd` is a live command buffer outside any pass.
unsafe fn feed(
   cmd: Handle,
   area: Rect,
   job: &Job,
   bytecode: &Bytecode,
   uniforms: &mut Uniforms,
) -> Result<Sets, String> {
   // SAFETY: forwarded from the caller.
   let picture = unsafe { show(cmd, job.generation, bytecode.image.as_ref()) }?;
   let params = if bytecode.params {
      // SAFETY: forwarded from the caller.
      Some(unsafe { write_params(cmd, &uniforms.param) }?)
   } else {
      None
   };
   if bytecode.state_entry.is_none() {
      let frame = FRAMES.load(Ordering::Relaxed);
      // SAFETY: forwarded from the caller.
      unsafe { with_device(cmd, |known| known.retire_feedback(frame)) };
      return Ok(Sets {
         read: picture.map(|(_, set)| set),
         params,
      });
   }
   // SAFETY: forwarded from the caller.
   let state_pass = unsafe { state_pass(cmd) }?;
   // SAFETY: as above; the state pass is the device's own.
   let (pipeline, layout, next) =
      unsafe { pipeline(cmd, STATE_SHAPE, state_pass, job.generation, bytecode, true) }?;
   // At a `@resolution` below 100%, the shader draws a smaller buffer and
   // sees a smaller window.
   let extent = buffer_size(bytecode.resolution, (area.width, area.height));
   *uniforms = uniforms.shrunk(bytecode.resolution, extent);
   let picture = picture.map_or(0, |(view, _)| view);
   // SAFETY: as above, and the pipeline made the layouts the buffer needs.
   let turn = unsafe { turn(cmd, job.generation, extent.into(), picture) }?;
   uniforms.frame = frame_number(turn.frame);
   // The window pass keeps the window's size.
   let seen = in_buffer(*uniforms, extent.into(), turn.extent);
   let (
      Some(begin),
      Some(end),
      Some(bind),
      Some(bind_set),
      Some(push),
      Some(draw),
      Some(set_viewport),
      Some(set_scissor),
      Some(barrier),
      Some(clear),
   ) = (
      next.begin_render_pass,
      next.end_render_pass,
      next.bind_pipeline,
      next.bind_sets,
      next.push_constants,
      next.draw,
      next.set_viewport,
      next.set_scissor,
      next.pipeline_barrier,
      next.clear_color_image,
   )
   else {
      return Err("the driver lacks a call the state pass needs".to_owned());
   };
   // The buffer's own size, which lags the window's while it is resized.
   let [width, height] = turn.extent;
   let whole = Rect {
      x: 0,
      y: 0,
      width,
      height,
   };
   let viewport = full_viewport(whole);
   let blank = buffer_blank(bytecode.resolution, job.fallback).map(f32::to_bits);
   let into = RenderPassBeginInfo {
      s_type:       ty::RENDER_PASS_BEGIN_INFO,
      next:         std::ptr::null(),
      render_pass:  state_pass,
      framebuffer:  turn.framebuffer,
      area:         whole,
      clear_count:  1,
      clear_values: &raw const blank,
   };
   // SAFETY: `cmd` records outside any pass; everything recorded is the
   // device's own and every struct outlives the call reading it.
   unsafe {
      if let Some(images) = turn.clear {
         clear_buffer(cmd, barrier, clear, images);
      }
      begin(cmd, &raw const into, SUBPASS_CONTENTS_INLINE);
      bind(cmd, PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      let sets = Sets {
         read: Some(turn.previous),
         params,
      };
      bind_sets(cmd, bind_set, layout, sets);
      set_viewport(cmd, 0, 1, &raw const viewport);
      set_scissor(cmd, 0, 1, &raw const whole);
      push(
         cmd,
         layout,
         SHADER_STAGE_VERTEX | SHADER_STAGE_FRAGMENT,
         0,
         PUSH_SIZE,
         std::ptr::from_ref(&seen).cast(),
      );
      draw(cmd, 3, 1, 0, 0);
      end(cmd);
      // What wgpu set for the window pass before beginning it.
      if let Some((of, viewport)) = VIEWPORT.get()
         && of == cmd.addr()
      {
         set_viewport(cmd, 0, 1, &raw const viewport);
      }
      if let Some((of, scissor)) = SCISSOR.get()
         && of == cmd.addr()
      {
         set_scissor(cmd, 0, 1, &raw const scissor);
      }
   }
   Ok(Sets {
      read: Some(turn.current),
      params,
   })
}

#[expect(
   clippy::cast_precision_loss,
   reason = "frames past 2^24 only lose precision"
)]
const fn frame_number(frame: u32) -> f32 {
   frame as f32
}

/// `uniforms` as the state pass sees them while the buffer it draws into is
/// still `drawn` instead of the `wanted` size, as when the window was just
/// resized: the buffer's size, and the mouse moved with it.
#[expect(
   clippy::cast_precision_loss,
   reason = "render areas are far below 2^24 pixels wide"
)]
fn in_buffer(uniforms: Uniforms, wanted: [u32; 2], drawn: [u32; 2]) -> Uniforms {
   if drawn == wanted {
      return uniforms;
   }
   let [width, height] = drawn.map(|side| side as f32);
   let [wanted_width, wanted_height] = wanted.map(|side| side.max(1) as f32);
   let [x, y] = uniforms.mouse;
   Uniforms {
      resolution: [width, height],
      mouse: [x * width / wanted_width, y * height / wanted_height],
      ..uniforms
   }
}

#[expect(
   clippy::cast_precision_loss,
   reason = "render areas are far below 2^24 pixels wide"
)]
const fn full_viewport(area: Rect) -> Viewport {
   Viewport {
      x:         0.0,
      y:         0.0,
      width:     area.width as f32,
      height:    area.height as f32,
      min_depth: 0.0,
      max_depth: 1.0,
   }
}

/// Clears a new buffer's textures to zero, moving them to the general layout
/// they stay in. The state pass's first dependency waits for it.
///
/// # Safety
///
/// `cmd` is a live command buffer outside any pass, and `images` are new
/// images of its device.
unsafe fn clear_buffer(
   cmd: Handle,
   barrier: PipelineBarrierFn,
   clear: ClearColorImageFn,
   images: [u64; 2],
) {
   let to_general = images.map(|image| {
      ImageBarrier {
         s_type: ty::IMAGE_MEMORY_BARRIER,
         next: std::ptr::null(),
         src_access: 0,
         dst_access: ACCESS_TRANSFER_WRITE,
         old_layout: IMAGE_LAYOUT_UNDEFINED,
         new_layout: IMAGE_LAYOUT_GENERAL,
         src_queue: QUEUE_FAMILY_IGNORED,
         dst_queue: QUEUE_FAMILY_IGNORED,
         image,
         range: COLOR_IMAGE,
      }
   });
   let zero = [0_u32; 4];
   let range = COLOR_IMAGE;
   // SAFETY: forwarded from the caller; every struct outlives the call
   // reading it.
   unsafe {
      barrier(
         cmd,
         STAGE_TOP_OF_PIPE,
         STAGE_TRANSFER,
         0,
         0,
         std::ptr::null(),
         0,
         std::ptr::null(),
         2,
         to_general.as_ptr(),
      );
      for image in images {
         clear(
            cmd,
            image,
            IMAGE_LAYOUT_GENERAL,
            &raw const zero,
            1,
            &raw const range,
         );
      }
   }
}

/// The render pass `state` draws in, made on first use.
///
/// # Safety
///
/// `cmd` is a live command buffer.
unsafe fn state_pass(cmd: Handle) -> Result<u64, String> {
   // SAFETY: forwarded from the caller.
   let known = unsafe { with_device(cmd, |known| (known.state_pass, known.handle, known.next)) };
   let (pass, device, next) = known.ok_or("the command buffer's device is unknown")?;
   if pass != 0 {
      return Ok(pass);
   }
   let device = std::ptr::with_exposed_provenance_mut::<c_void>(device);
   // SAFETY: `device` is live while it records.
   let pass = unsafe { create_state_pass(device, &next) }?;
   // SAFETY: forwarded from the caller.
   unsafe { with_device(cmd, |known| known.state_pass = pass) };
   Ok(pass)
}

/// # Safety
///
/// `device` is live and `next` its next layer.
unsafe fn create_state_pass(device: Handle, next: &Next) -> Result<u64, String> {
   let create = next
      .create_render_pass
      .ok_or("the driver has no vkCreateRenderPass")?;
   let attachment = AttachmentDescription {
      flags:            0,
      format:           STATE_SHAPE.format,
      samples:          STATE_SHAPE.samples,
      load_op:          STATE_SHAPE.load_op,
      store_op:         ATTACHMENT_STORE_OP_STORE,
      stencil_load_op:  ATTACHMENT_LOAD_OP_DONT_CARE,
      stencil_store_op: ATTACHMENT_STORE_OP_DONT_CARE,
      initial_layout:   IMAGE_LAYOUT_GENERAL,
      final_layout:     IMAGE_LAYOUT_GENERAL,
   };
   let color = AttachmentReference {
      attachment: 0,
      layout:     IMAGE_LAYOUT_GENERAL,
   };
   let subpass = SubpassDescription {
      flags:          0,
      bind_point:     PIPELINE_BIND_POINT_GRAPHICS,
      input_count:    0,
      inputs:         std::ptr::null(),
      color_count:    1,
      colors:         &raw const color,
      resolves:       std::ptr::null(),
      depth:          std::ptr::null(),
      preserve_count: 0,
      preserves:      std::ptr::null(),
   };
   let dependencies = [
      // Waits for the clear, for the frame before drawing what this reads,
      // and for the frames before reading what this draws over.
      SubpassDependency {
         src_subpass: SUBPASS_EXTERNAL,
         dst_subpass: 0,
         src_stages:  STAGE_TRANSFER | STAGE_COLOR_ATTACHMENT_OUTPUT | STAGE_FRAGMENT_SHADER,
         dst_stages:  STAGE_COLOR_ATTACHMENT_OUTPUT | STAGE_FRAGMENT_SHADER,
         src_access:  ACCESS_TRANSFER_WRITE | ACCESS_COLOR_ATTACHMENT_WRITE,
         dst_access:  ACCESS_COLOR_ATTACHMENT_READ
            | ACCESS_COLOR_ATTACHMENT_WRITE
            | ACCESS_SHADER_READ,
         flags:       0,
      },
      // Makes what this drew visible to the window pass reading it.
      SubpassDependency {
         src_subpass: 0,
         dst_subpass: SUBPASS_EXTERNAL,
         src_stages:  STAGE_COLOR_ATTACHMENT_OUTPUT,
         dst_stages:  STAGE_FRAGMENT_SHADER,
         src_access:  ACCESS_COLOR_ATTACHMENT_WRITE,
         dst_access:  ACCESS_SHADER_READ,
         flags:       0,
      },
   ];
   let info = RenderPassCreateInfo {
      s_type:           ty::RENDER_PASS_CREATE_INFO,
      next:             std::ptr::null(),
      flags:            0,
      attachment_count: 1,
      attachments:      &raw const attachment,
      subpass_count:    1,
      subpasses:        &raw const subpass,
      dependency_count: 2,
      dependencies:     dependencies.as_ptr().cast(),
   };
   let mut pass = 0;
   // SAFETY: forwarded from the caller; `info` and all it points to outlive
   // the call.
   let result = unsafe { create(device, &raw const info, std::ptr::null(), &raw mut pass) };
   if result != SUCCESS {
      return Err(format!(
         "vkCreateRenderPass failed for the state pass ({result})"
      ));
   }
   Ok(pass)
}

/// This frame's turn of the buffer `state` draws: made, or made again when
/// the theme or the size changed, and moved on a frame.
///
/// # Safety
///
/// `cmd` is a live command buffer of a device with its layouts and state
/// pass made, and `picture` 0 or a view of its own the shader reads.
unsafe fn turn(
   cmd: Handle,
   generation: u64,
   extent: [u32; 2],
   picture: u64,
) -> Result<Turn, String> {
   let frame = FRAMES.load(Ordering::Relaxed);
   // SAFETY: forwarded from the caller.
   let known = unsafe {
      with_device(cmd, |known| {
         // A window being resized changes size every frame: until the buffer
         // retired last is destroyed, the one of the size before draws on, so
         // a drag keeps at most two buffers instead of one per frame.
         let waiting = !known.old_buffers.is_empty();
         let stale = known.feedback.as_ref().is_some_and(|buffer| {
            buffer.generation != generation || (buffer.extent != extent && !waiting)
         });
         if stale {
            known.retire_feedback(frame);
         }
         (
            known.feedback.as_mut().map(Feedback::turn),
            known.handle,
            known.next,
            known.local_memory,
            known.set_layout,
            known.state_pass,
         )
      })
   };
   let (turn, device, next, local_memory, set_layout, state_pass) =
      known.ok_or("the command buffer's device is unknown")?;
   if let Some(turn) = turn {
      return Ok(turn);
   }
   let device = std::ptr::with_exposed_provenance_mut::<c_void>(device);
   let mut buffer = Feedback {
      generation,
      extent,
      images: [0; 2],
      memory: [0; 2],
      views: [0; 2],
      framebuffers: [0; 2],
      pool: 0,
      sets: [0; 2],
      next: 0,
      frame: 0,
      fresh: true,
   };
   // SAFETY: `device` is live while it records, and the layouts and pass
   // are its own.
   let made = unsafe {
      make_feedback(
         device,
         &next,
         local_memory,
         set_layout,
         state_pass,
         picture,
         &mut buffer,
      )
   };
   if let Err(err) = made {
      // SAFETY: as above; nothing drew with it.
      unsafe { buffer.destroy(device, &next) };
      return Err(err);
   }
   info!(
      "theme shader: made the {}x{} buffer the state pass draws into",
      extent[0],
      extent[1]
   );
   let turn = buffer.turn();
   // SAFETY: forwarded from the caller.
   unsafe {
      with_device(cmd, |known| {
         known.retire_feedback(frame);
         known.feedback = Some(buffer);
      })
   };
   Ok(turn)
}

/// Makes `buffer`'s textures, views, framebuffers and descriptor sets, which
/// read `picture` too when it isn't 0, leaving what it made in `buffer` when
/// it fails.
///
/// # Safety
///
/// `device` is live, `next` its next layer, and `set_layout`, `state_pass`
/// and `picture` its own.
#[expect(
   clippy::too_many_lines,
   reason = "two textures and their views, made field by field"
)]
unsafe fn make_feedback(
   device: Handle,
   next: &Next,
   local_memory: u32,
   set_layout: u64,
   state_pass: u64,
   picture: u64,
   buffer: &mut Feedback,
) -> Result<(), String> {
   let missing = || "the driver lacks a call the buffer needs".to_owned();
   let create_image = next.create_image.ok_or_else(missing)?;
   let requirements = next.image_requirements.ok_or_else(missing)?;
   let allocate = next.allocate_memory.ok_or_else(missing)?;
   let bind_memory = next.bind_image_memory.ok_or_else(missing)?;
   let create_view = next.create_image_view.ok_or_else(missing)?;
   let create_framebuffer = next.create_framebuffer.ok_or_else(missing)?;
   let create_pool = next.create_pool.ok_or_else(missing)?;
   let allocate_sets = next.allocate_sets.ok_or_else(missing)?;
   let update_sets = next.update_sets.ok_or_else(missing)?;
   let check = |result: i32, what: &str| {
      if result == SUCCESS {
         Ok(())
      } else {
         Err(format!("{what} failed for the buffer ({result})"))
      }
   };
   // A call that fails leaves what it makes undefined, so that goes back to
   // null before the cleanup would destroy it.
   let made = |result: i32, out: &mut u64, what: &str| {
      if result != SUCCESS {
         *out = 0;
      }
      check(result, what)
   };
   let [width, height] = buffer.extent;
   let image_info = ImageCreateInfo {
      s_type:         ty::IMAGE_CREATE_INFO,
      next:           std::ptr::null(),
      flags:          0,
      image_type:     IMAGE_TYPE_2D,
      format:         STATE_SHAPE.format,
      extent:         [width, height, 1],
      mip_levels:     1,
      array_layers:   1,
      samples:        STATE_SHAPE.samples,
      tiling:         0,
      usage:          IMAGE_USAGE_COLOR_ATTACHMENT | IMAGE_USAGE_SAMPLED | IMAGE_USAGE_TRANSFER_DST,
      sharing_mode:   0,
      queue_count:    0,
      queues:         std::ptr::null(),
      initial_layout: IMAGE_LAYOUT_UNDEFINED,
   };
   // SAFETY: forwarded from the caller; every out pointer is writable and
   // every struct outlives the call reading it.
   unsafe {
      for at in 0..2 {
         made(
            create_image(
               device,
               &raw const image_info,
               std::ptr::null(),
               &raw mut buffer.images[at],
            ),
            &mut buffer.images[at],
            "vkCreateImage",
         )?;
         let image = buffer.images[at];
         let mut needs = MemoryRequirements {
            size:      0,
            alignment: 0,
            type_bits: 0,
         };
         requirements(device, image, &raw mut needs);
         let local = needs.type_bits & local_memory;
         let kinds = if local == 0 { needs.type_bits } else { local };
         if kinds == 0 {
            return Err("no memory type fits the buffer".to_owned());
         }
         let memory_info = MemoryAllocateInfo {
            s_type:     ty::MEMORY_ALLOCATE_INFO,
            next:       std::ptr::null(),
            size:       needs.size,
            type_index: kinds.trailing_zeros(),
         };
         made(
            allocate(
               device,
               &raw const memory_info,
               std::ptr::null(),
               &raw mut buffer.memory[at],
            ),
            &mut buffer.memory[at],
            "vkAllocateMemory",
         )?;
         check(
            bind_memory(device, image, buffer.memory[at], 0),
            "vkBindImageMemory",
         )?;
         let view_info = ImageViewCreateInfo {
            s_type: ty::IMAGE_VIEW_CREATE_INFO,
            next: std::ptr::null(),
            flags: 0,
            image,
            view_type: IMAGE_VIEW_TYPE_2D,
            format: STATE_SHAPE.format,
            components: [0; 4],
            range: COLOR_IMAGE,
         };
         made(
            create_view(
               device,
               &raw const view_info,
               std::ptr::null(),
               &raw mut buffer.views[at],
            ),
            &mut buffer.views[at],
            "vkCreateImageView",
         )?;
         let framebuffer_info = FramebufferCreateInfo {
            s_type: ty::FRAMEBUFFER_CREATE_INFO,
            next: std::ptr::null(),
            flags: 0,
            render_pass: state_pass,
            attachment_count: 1,
            attachments: &raw const buffer.views[at],
            width,
            height,
            layers: 1,
         };
         made(
            create_framebuffer(
               device,
               &raw const framebuffer_info,
               std::ptr::null(),
               &raw mut buffer.framebuffers[at],
            ),
            &mut buffer.framebuffers[at],
            "vkCreateFramebuffer",
         )?;
      }
      // Each set reads one texture and the picture.
      let size = PoolSize {
         kind:  DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         count: 4,
      };
      let pool_info = PoolCreateInfo {
         s_type:     ty::DESCRIPTOR_POOL_CREATE_INFO,
         next:       std::ptr::null(),
         flags:      0,
         max_sets:   2,
         size_count: 1,
         sizes:      &raw const size,
      };
      made(
         create_pool(
            device,
            &raw const pool_info,
            std::ptr::null(),
            &raw mut buffer.pool,
         ),
         &mut buffer.pool,
         "vkCreateDescriptorPool",
      )?;
      let layouts = [set_layout; 2];
      let sets_info = SetAllocateInfo {
         s_type:  ty::DESCRIPTOR_SET_ALLOCATE_INFO,
         next:    std::ptr::null(),
         pool:    buffer.pool,
         count:   2,
         layouts: layouts.as_ptr(),
      };
      check(
         allocate_sets(device, &raw const sets_info, buffer.sets.as_mut_ptr()),
         "vkAllocateDescriptorSets",
      )?;
      let images = buffer.views.map(|view| {
         ImageInfo {
            sampler: 0,
            view,
            layout: IMAGE_LAYOUT_GENERAL,
         }
      });
      let writes = [0, 1].map(|at| {
         WriteSet {
            s_type:      ty::WRITE_DESCRIPTOR_SET,
            next:        std::ptr::null(),
            set:         buffer.sets[at],
            binding:     BUFFER_BINDING,
            element:     0,
            count:       1,
            kind:        DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            images:      &raw const images[at],
            buffers:     std::ptr::null(),
            texel_views: std::ptr::null(),
         }
      });
      update_sets(device, 2, writes.as_ptr(), 0, std::ptr::null());
      if picture != 0 {
         let shown = ImageInfo {
            sampler: 0,
            view:    picture,
            layout:  IMAGE_LAYOUT_GENERAL,
         };
         let writes = buffer.sets.map(|set| {
            WriteSet {
               s_type: ty::WRITE_DESCRIPTOR_SET,
               next: std::ptr::null(),
               set,
               binding: IMAGE_BINDING,
               element: 0,
               count: 1,
               kind: DESCRIPTOR_TYPE_SAMPLED_IMAGE,
               images: &raw const shown,
               buffers: std::ptr::null(),
               texel_views: std::ptr::null(),
            }
         });
         update_sets(device, 2, writes.as_ptr(), 0, std::ptr::null());
      }
   }
   Ok(())
}

/// The theme's picture on `cmd`'s device for `generation`: its view and the
/// descriptor set reading it, made and uploaded on first use. Without one,
/// retires the picture shown before.
///
/// # Safety
///
/// `cmd` is a live command buffer outside any pass.
unsafe fn show(
   cmd: Handle,
   generation: u64,
   picture: Option<&Picture>,
) -> Result<Option<(u64, u64)>, String> {
   let frame = FRAMES.load(Ordering::Relaxed);
   let Some(picture) = picture else {
      // SAFETY: forwarded from the caller.
      unsafe { with_device(cmd, |known| known.retire_picture(frame)) };
      return Ok(None);
   };
   // SAFETY: forwarded from the caller.
   let (_, set_layout) = unsafe { layouts(cmd) }?;
   // SAFETY: forwarded from the caller.
   let known = unsafe {
      with_device(cmd, |known| {
         let stale = known
            .picture
            .as_ref()
            .is_some_and(|shown| shown.generation != generation);
         if stale {
            known.retire_picture(frame);
         }
         (
            known.picture.as_ref().map(|shown| (shown.view, shown.set)),
            known.handle,
            known.next,
            [known.local_memory, known.host_memory],
         )
      })
   };
   let (live, device, next, memory) = known.ok_or("the command buffer's device is unknown")?;
   if live.is_some() {
      return Ok(live);
   }
   let device = std::ptr::with_exposed_provenance_mut::<c_void>(device);
   let mut shown = Shown {
      generation,
      image: 0,
      memory: 0,
      view: 0,
      pool: 0,
      set: 0,
      staging: [0; 2],
      made: frame,
   };
   // SAFETY: `device` is live while it records and `set_layout` is its own;
   // `cmd` records outside any pass.
   let made = unsafe {
      make_shown(device, &next, memory, set_layout, picture, &mut shown)
         .and_then(|()| upload(cmd, &next, &shown, picture))
   };
   if let Err(err) = made {
      // SAFETY: as above; nothing drew with it.
      unsafe { shown.destroy(device, &next) };
      return Err(err);
   }
   info!(
      "theme shader: uploading the {}x{} picture",
      picture.width,
      picture.height
   );
   let live = (shown.view, shown.set);
   // SAFETY: forwarded from the caller.
   unsafe {
      with_device(cmd, |known| {
         known.retire_picture(frame);
         known.picture = Some(shown);
      })
   };
   Ok(Some(live))
}

/// Makes `shown`'s image, its view and the set reading it, and the host copy
/// of `picture` the upload reads, leaving what it made in `shown` when it
/// fails. `memory` holds the device's local then host memory types.
///
/// # Safety
///
/// `device` is live, `next` its next layer, and `set_layout` its own.
#[expect(
   clippy::too_many_lines,
   reason = "an image, a buffer and a set, made field by field"
)]
unsafe fn make_shown(
   device: Handle,
   next: &Next,
   [local_memory, host_memory]: [u32; 2],
   set_layout: u64,
   picture: &Picture,
   shown: &mut Shown,
) -> Result<(), String> {
   let missing = || "the driver lacks a call the picture needs".to_owned();
   let create_image = next.create_image.ok_or_else(missing)?;
   let image_requirements = next.image_requirements.ok_or_else(missing)?;
   let allocate = next.allocate_memory.ok_or_else(missing)?;
   let bind_image_memory = next.bind_image_memory.ok_or_else(missing)?;
   let create_view = next.create_image_view.ok_or_else(missing)?;
   let create_buffer = next.create_buffer.ok_or_else(missing)?;
   let buffer_requirements = next.buffer_requirements.ok_or_else(missing)?;
   let bind_buffer_memory = next.bind_buffer_memory.ok_or_else(missing)?;
   let map = next.map_memory.ok_or_else(missing)?;
   let unmap = next.unmap_memory.ok_or_else(missing)?;
   let create_pool = next.create_pool.ok_or_else(missing)?;
   let allocate_sets = next.allocate_sets.ok_or_else(missing)?;
   let update_sets = next.update_sets.ok_or_else(missing)?;
   next.pipeline_barrier.ok_or_else(missing)?;
   next.copy_buffer_to_image.ok_or_else(missing)?;
   let check = |result: i32, what: &str| {
      if result == SUCCESS {
         Ok(())
      } else {
         Err(format!("{what} failed for the picture ({result})"))
      }
   };
   // A call that fails leaves what it makes undefined, so that goes back to
   // null before the cleanup would destroy it.
   let made = |result: i32, out: &mut u64, what: &str| {
      if result != SUCCESS {
         *out = 0;
      }
      check(result, what)
   };
   let bytes = u64::from(picture.width) * u64::from(picture.height) * 4;
   if bytes == 0 || usize::try_from(bytes).ok() != Some(picture.rgba.len()) {
      return Err(format!("the {picture:?} doesn't hold its pixels"));
   }
   let image_info = ImageCreateInfo {
      s_type:         ty::IMAGE_CREATE_INFO,
      next:           std::ptr::null(),
      flags:          0,
      image_type:     IMAGE_TYPE_2D,
      format:         FORMAT_R8G8B8A8_UNORM,
      extent:         [picture.width, picture.height, 1],
      mip_levels:     1,
      array_layers:   1,
      samples:        1,
      tiling:         0,
      usage:          IMAGE_USAGE_SAMPLED | IMAGE_USAGE_TRANSFER_DST,
      sharing_mode:   0,
      queue_count:    0,
      queues:         std::ptr::null(),
      initial_layout: IMAGE_LAYOUT_UNDEFINED,
   };
   let buffer_info = BufferCreateInfo {
      s_type:       ty::BUFFER_CREATE_INFO,
      next:         std::ptr::null(),
      flags:        0,
      size:         bytes,
      usage:        BUFFER_USAGE_TRANSFER_SRC,
      sharing_mode: 0,
      queue_count:  0,
      queues:       std::ptr::null(),
   };
   // The first memory type of `kinds` that `needs` allows.
   let allocate_for = |needs: &MemoryRequirements, kinds: u32, out: &mut u64| {
      let fits = needs.type_bits & kinds;
      if fits == 0 {
         return Err("no memory type fits the picture".to_owned());
      }
      let info = MemoryAllocateInfo {
         s_type:     ty::MEMORY_ALLOCATE_INFO,
         next:       std::ptr::null(),
         size:       needs.size,
         type_index: fits.trailing_zeros(),
      };
      // SAFETY: forwarded from the caller; `info` outlives the call and
      // `out` is writable.
      let result = unsafe { allocate(device, &raw const info, std::ptr::null(), &raw mut *out) };
      made(result, out, "vkAllocateMemory")
   };
   let mut needs = MemoryRequirements {
      size:      0,
      alignment: 0,
      type_bits: 0,
   };
   // SAFETY: forwarded from the caller; every out pointer is writable and
   // every struct outlives the call reading it. The mapping holds `bytes`
   // bytes, as many as the picture's pixels (checked above).
   unsafe {
      made(
         create_image(
            device,
            &raw const image_info,
            std::ptr::null(),
            &raw mut shown.image,
         ),
         &mut shown.image,
         "vkCreateImage",
      )?;
      image_requirements(device, shown.image, &raw mut needs);
      // Any memory will do on a device without local memory, like a CPU
      // driver.
      let local = if needs.type_bits & local_memory == 0 {
         u32::MAX
      } else {
         local_memory
      };
      allocate_for(&needs, local, &mut shown.memory)?;
      check(
         bind_image_memory(device, shown.image, shown.memory, 0),
         "vkBindImageMemory",
      )?;
      let view_info = ImageViewCreateInfo {
         s_type:     ty::IMAGE_VIEW_CREATE_INFO,
         next:       std::ptr::null(),
         flags:      0,
         image:      shown.image,
         view_type:  IMAGE_VIEW_TYPE_2D,
         format:     FORMAT_R8G8B8A8_UNORM,
         components: [0; 4],
         range:      COLOR_IMAGE,
      };
      made(
         create_view(
            device,
            &raw const view_info,
            std::ptr::null(),
            &raw mut shown.view,
         ),
         &mut shown.view,
         "vkCreateImageView",
      )?;
      made(
         create_buffer(
            device,
            &raw const buffer_info,
            std::ptr::null(),
            &raw mut shown.staging[0],
         ),
         &mut shown.staging[0],
         "vkCreateBuffer",
      )?;
      buffer_requirements(device, shown.staging[0], &raw mut needs);
      allocate_for(&needs, host_memory, &mut shown.staging[1])?;
      check(
         bind_buffer_memory(device, shown.staging[0], shown.staging[1], 0),
         "vkBindBufferMemory",
      )?;
      let mut mapped = std::ptr::null_mut();
      check(
         map(device, shown.staging[1], 0, bytes, 0, &raw mut mapped),
         "vkMapMemory",
      )?;
      if mapped.is_null() {
         return Err("vkMapMemory gave no pointer for the picture".to_owned());
      }
      std::ptr::copy_nonoverlapping(
         picture.rgba.as_ptr(),
         mapped.cast::<u8>(),
         picture.rgba.len(),
      );
      unmap(device, shown.staging[1]);
      // The set's layout has two image bindings, even though this set only
      // writes the picture's.
      let size = PoolSize {
         kind:  DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         count: 2,
      };
      let pool_info = PoolCreateInfo {
         s_type:     ty::DESCRIPTOR_POOL_CREATE_INFO,
         next:       std::ptr::null(),
         flags:      0,
         max_sets:   1,
         size_count: 1,
         sizes:      &raw const size,
      };
      made(
         create_pool(
            device,
            &raw const pool_info,
            std::ptr::null(),
            &raw mut shown.pool,
         ),
         &mut shown.pool,
         "vkCreateDescriptorPool",
      )?;
      let sets_info = SetAllocateInfo {
         s_type:  ty::DESCRIPTOR_SET_ALLOCATE_INFO,
         next:    std::ptr::null(),
         pool:    shown.pool,
         count:   1,
         layouts: &raw const set_layout,
      };
      check(
         allocate_sets(device, &raw const sets_info, &raw mut shown.set),
         "vkAllocateDescriptorSets",
      )?;
      let image = ImageInfo {
         sampler: 0,
         view:    shown.view,
         layout:  IMAGE_LAYOUT_GENERAL,
      };
      let write = WriteSet {
         s_type:      ty::WRITE_DESCRIPTOR_SET,
         next:        std::ptr::null(),
         set:         shown.set,
         binding:     IMAGE_BINDING,
         element:     0,
         count:       1,
         kind:        DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         images:      &raw const image,
         buffers:     std::ptr::null(),
         texel_views: std::ptr::null(),
      };
      update_sets(device, 1, &raw const write, 0, std::ptr::null());
   }
   Ok(())
}

/// Records the copy of `shown`'s host copy into its image, which stays in
/// the general layout shaders read it in, and makes it visible to them.
///
/// # Safety
///
/// `cmd` is a live command buffer outside any pass, of the device that made
/// `shown` from `picture`.
unsafe fn upload(cmd: Handle, next: &Next, shown: &Shown, picture: &Picture) -> Result<(), String> {
   let (Some(barrier), Some(copy)) = (next.pipeline_barrier, next.copy_buffer_to_image) else {
      return Err("the driver has no vkCmdCopyBufferToImage".to_owned());
   };
   let image_barrier = |src_access, dst_access, old_layout| {
      ImageBarrier {
         s_type: ty::IMAGE_MEMORY_BARRIER,
         next: std::ptr::null(),
         src_access,
         dst_access,
         old_layout,
         new_layout: IMAGE_LAYOUT_GENERAL,
         src_queue: QUEUE_FAMILY_IGNORED,
         dst_queue: QUEUE_FAMILY_IGNORED,
         image: shown.image,
         range: COLOR_IMAGE,
      }
   };
   let to_general = image_barrier(0, ACCESS_TRANSFER_WRITE, IMAGE_LAYOUT_UNDEFINED);
   let readable = image_barrier(
      ACCESS_TRANSFER_WRITE,
      ACCESS_SHADER_READ,
      IMAGE_LAYOUT_GENERAL,
   );
   let region = BufferImageCopy {
      offset:       0,
      row_length:   0,
      image_height: 0,
      layers:       [IMAGE_ASPECT_COLOR, 0, 0, 1],
      image_offset: [0; 3],
      extent:       [picture.width, picture.height, 1],
   };
   // SAFETY: forwarded from the caller; every struct outlives the call
   // reading it.
   unsafe {
      barrier(
         cmd,
         STAGE_TOP_OF_PIPE,
         STAGE_TRANSFER,
         0,
         0,
         std::ptr::null(),
         0,
         std::ptr::null(),
         1,
         &raw const to_general,
      );
      copy(
         cmd,
         shown.staging[0],
         shown.image,
         IMAGE_LAYOUT_GENERAL,
         1,
         &raw const region,
      );
      barrier(
         cmd,
         STAGE_TRANSFER,
         STAGE_FRAGMENT_SHADER,
         0,
         0,
         std::ptr::null(),
         0,
         std::ptr::null(),
         1,
         &raw const readable,
      );
   }
   Ok(())
}

/// The pipeline layout every background shares and its descriptor set
/// layout, made on first use.
///
/// # Safety
///
/// `cmd` is a live command buffer.
unsafe fn layouts(cmd: Handle) -> Result<(u64, u64), String> {
   // SAFETY: forwarded from the caller.
   let known = unsafe {
      with_device(cmd, |known| {
         (
            known.layout,
            known.set_layout,
            known.handle,
            known.next,
            known.local_memory,
         )
      })
   };
   let (layout, set_layout, device, next, local_memory) =
      known.ok_or("the command buffer's device is unknown")?;
   if layout != 0 {
      return Ok((layout, set_layout));
   }
   let device = std::ptr::with_exposed_provenance_mut::<c_void>(device);
   let mut params = Params::default();
   // SAFETY: `device` is live while it records.
   let made = unsafe {
      make_params(device, &next, local_memory, &mut params)
         .and_then(|()| create_layout(device, &next, params.set_layout))
   };
   let (layout, set_layout) = match made {
      Ok(made) => made,
      Err(err) => {
         // SAFETY: as above; nothing drew with it.
         unsafe { params.destroy(device, &next) };
         return Err(err);
      },
   };
   // SAFETY: forwarded from the caller.
   unsafe {
      with_device(cmd, |known| {
         known.layout = layout;
         known.set_layout = set_layout;
         known.params = params;
      })
   };
   Ok((layout, set_layout))
}

/// Makes `params`' buffer, its memory and the set reading it, leaving what
/// it made in `params` when it fails. `local_memory` holds the device's
/// local memory types.
///
/// # Safety
///
/// `device` is live and `next` its next layer.
unsafe fn make_params(
   device: Handle,
   next: &Next,
   local_memory: u32,
   params: &mut Params,
) -> Result<(), String> {
   let missing = || "the driver lacks a call the params need".to_owned();
   let create_set_layout = next.create_set_layout.ok_or_else(missing)?;
   let create_buffer = next.create_buffer.ok_or_else(missing)?;
   let buffer_requirements = next.buffer_requirements.ok_or_else(missing)?;
   let allocate = next.allocate_memory.ok_or_else(missing)?;
   let bind_buffer_memory = next.bind_buffer_memory.ok_or_else(missing)?;
   let create_pool = next.create_pool.ok_or_else(missing)?;
   let allocate_sets = next.allocate_sets.ok_or_else(missing)?;
   let update_sets = next.update_sets.ok_or_else(missing)?;
   next.update_buffer.ok_or_else(missing)?;
   next.pipeline_barrier.ok_or_else(missing)?;
   // A call that fails leaves what it makes undefined, so that goes back to
   // null before the cleanup would destroy it.
   let made = |result: i32, out: &mut u64, what: &str| {
      if result == SUCCESS {
         Ok(())
      } else {
         *out = 0;
         Err(format!("{what} failed for the params ({result})"))
      }
   };
   let binding = SetLayoutBinding {
      binding:  0,
      kind:     DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      count:    1,
      stages:   SHADER_STAGE_FRAGMENT,
      samplers: std::ptr::null(),
   };
   let set_info = SetLayoutCreateInfo {
      s_type:   ty::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      next:     std::ptr::null(),
      flags:    0,
      count:    1,
      bindings: &raw const binding,
   };
   let bytes = size_of::<crate::params::Block>() as u64;
   let buffer_info = BufferCreateInfo {
      s_type:       ty::BUFFER_CREATE_INFO,
      next:         std::ptr::null(),
      flags:        0,
      size:         bytes,
      usage:        BUFFER_USAGE_UNIFORM | BUFFER_USAGE_TRANSFER_DST,
      sharing_mode: 0,
      queue_count:  0,
      queues:       std::ptr::null(),
   };
   let size = PoolSize {
      kind:  DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      count: 1,
   };
   let pool_info = PoolCreateInfo {
      s_type:     ty::DESCRIPTOR_POOL_CREATE_INFO,
      next:       std::ptr::null(),
      flags:      0,
      max_sets:   1,
      size_count: 1,
      sizes:      &raw const size,
   };
   let mut needs = MemoryRequirements {
      size:      0,
      alignment: 0,
      type_bits: 0,
   };
   // SAFETY: forwarded from the caller; every out pointer is writable and
   // every struct outlives the call reading it.
   unsafe {
      made(
         create_set_layout(
            device,
            &raw const set_info,
            std::ptr::null(),
            &raw mut params.set_layout,
         ),
         &mut params.set_layout,
         "vkCreateDescriptorSetLayout",
      )?;
      made(
         create_buffer(
            device,
            &raw const buffer_info,
            std::ptr::null(),
            &raw mut params.buffer,
         ),
         &mut params.buffer,
         "vkCreateBuffer",
      )?;
      buffer_requirements(device, params.buffer, &raw mut needs);
      // Any memory will do on a device without local memory, like a CPU
      // driver: only `vkCmdUpdateBuffer` writes it.
      let kinds = if needs.type_bits & local_memory == 0 {
         needs.type_bits
      } else {
         needs.type_bits & local_memory
      };
      if kinds == 0 {
         return Err("no memory type fits the params".to_owned());
      }
      let memory_info = MemoryAllocateInfo {
         s_type:     ty::MEMORY_ALLOCATE_INFO,
         next:       std::ptr::null(),
         size:       needs.size,
         type_index: kinds.trailing_zeros(),
      };
      made(
         allocate(
            device,
            &raw const memory_info,
            std::ptr::null(),
            &raw mut params.memory,
         ),
         &mut params.memory,
         "vkAllocateMemory",
      )?;
      let bound = bind_buffer_memory(device, params.buffer, params.memory, 0);
      if bound != SUCCESS {
         return Err(format!(
            "vkBindBufferMemory failed for the params ({bound})"
         ));
      }
      made(
         create_pool(
            device,
            &raw const pool_info,
            std::ptr::null(),
            &raw mut params.pool,
         ),
         &mut params.pool,
         "vkCreateDescriptorPool",
      )?;
      let sets_info = SetAllocateInfo {
         s_type:  ty::DESCRIPTOR_SET_ALLOCATE_INFO,
         next:    std::ptr::null(),
         pool:    params.pool,
         count:   1,
         layouts: &raw const params.set_layout,
      };
      made(
         allocate_sets(device, &raw const sets_info, &raw mut params.set),
         &mut params.set,
         "vkAllocateDescriptorSets",
      )?;
      let buffer = BufferInfo {
         buffer: params.buffer,
         offset: 0,
         range:  bytes,
      };
      let write = WriteSet {
         s_type:      ty::WRITE_DESCRIPTOR_SET,
         next:        std::ptr::null(),
         set:         params.set,
         binding:     0,
         element:     0,
         count:       1,
         kind:        DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         images:      std::ptr::null(),
         buffers:     &raw const buffer,
         texel_views: std::ptr::null(),
      };
      update_sets(device, 1, &raw const write, 0, std::ptr::null());
   }
   Ok(())
}

/// Records `block` into the device's params buffer, ordered after every
/// draw before it that read the buffer and before every draw after it, and
/// returns the set that reads it.
///
/// # Safety
///
/// `cmd` is a live command buffer outside any pass.
unsafe fn write_params(cmd: Handle, block: &crate::params::Block) -> Result<u64, String> {
   // SAFETY: forwarded from the caller.
   unsafe { layouts(cmd) }?;
   // SAFETY: forwarded from the caller.
   let known = unsafe { with_device(cmd, |known| (known.params, known.next)) };
   let (params, next) = known.ok_or("the command buffer's device is unknown")?;
   let (Some(barrier), Some(update)) = (next.pipeline_barrier, next.update_buffer) else {
      return Err("the driver has no vkCmdUpdateBuffer".to_owned());
   };
   let visible = MemoryBarrier {
      s_type:     ty::MEMORY_BARRIER,
      next:       std::ptr::null(),
      src_access: ACCESS_TRANSFER_WRITE,
      dst_access: ACCESS_UNIFORM_READ,
   };
   // SAFETY: `cmd` records outside any pass, the buffer is the device's own
   // and holds all of `block`, and every struct outlives the call reading
   // it.
   unsafe {
      // The frames before still read the old values: wait for them, which
      // needs no memory barrier for a write after reads.
      barrier(
         cmd,
         STAGE_FRAGMENT_SHADER,
         STAGE_TRANSFER,
         0,
         0,
         std::ptr::null(),
         0,
         std::ptr::null(),
         0,
         std::ptr::null(),
      );
      update(
         cmd,
         params.buffer,
         0,
         size_of::<crate::params::Block>() as u64,
         std::ptr::from_ref(block).cast(),
      );
      barrier(
         cmd,
         STAGE_TRANSFER,
         STAGE_FRAGMENT_SHADER,
         0,
         1,
         (&raw const visible).cast(),
         0,
         std::ptr::null(),
         0,
         std::ptr::null(),
      );
   }
   Ok(params.set)
}

/// The pipeline drawing `generation` into `render_pass`, built on first use.
///
/// # Safety
///
/// `cmd` is a live command buffer of the device that created `render_pass`.
unsafe fn pipeline(
   cmd: Handle,
   pass: WindowPass,
   render_pass: u64,
   generation: u64,
   bytecode: &Bytecode,
   offscreen: bool,
) -> Result<(u64, u64, Next), String> {
   let frame = FRAMES.load(Ordering::Relaxed);
   // SAFETY: forwarded from the caller.
   let known = unsafe {
      with_device(cmd, |known| {
         known.retire(frame, |live| live.generation == generation);
         let live = known
            .pipelines
            .iter()
            .find(|live| live.pass == render_pass)
            .map(|live| live.handle);
         (live, known.layout, known.handle, known.next)
      })
   };
   let (live, layout, device, next) = known.ok_or("the command buffer's device is unknown")?;
   if let Some(live) = live {
      return Ok((live, layout, next));
   }
   let device = std::ptr::with_exposed_provenance_mut::<c_void>(device);
   let layout = if layout == 0 {
      // SAFETY: forwarded from the caller.
      unsafe { layouts(cmd) }?.0
   } else {
      layout
   };
   // SAFETY: `device` is live and `layout` and `render_pass` are its own.
   let pipeline = unsafe {
      create_pipeline(
         device,
         &next,
         layout,
         render_pass,
         pass,
         bytecode,
         offscreen,
      )
   }?;
   // SAFETY: forwarded from the caller.
   unsafe {
      with_device(cmd, |known| {
         known.pipelines.push(Pipeline {
            pass: render_pass,
            generation,
            handle: pipeline,
         });
      });
   }
   info!(
      "theme shader: built a {} pipeline for render pass {render_pass:#x} ({} samples, format {})",
      if offscreen { "state" } else { "background" },
      pass.samples,
      pass.format
   );
   Ok((pipeline, layout, next))
}

/// The pipeline layout every background shares and its descriptor set
/// layout, holding the buffer `state` draws and the theme's picture, with
/// `params_layout` as set [`SPIRV_PARAM_SET`].
///
/// # Safety
///
/// `device` is live, `next` its next layer and `params_layout` its own.
unsafe fn create_layout(
   device: Handle,
   next: &Next,
   params_layout: u64,
) -> Result<(u64, u64), String> {
   let (Some(create), Some(create_set_layout), Some(destroy_set_layout)) = (
      next.create_pipeline_layout,
      next.create_set_layout,
      next.destroy_set_layout,
   ) else {
      return Err("the driver has no vkCreatePipelineLayout".to_owned());
   };
   // A shader reading neither leaves them unwritten, which Vulkan allows.
   let bindings = [BUFFER_BINDING, IMAGE_BINDING].map(|binding| {
      SetLayoutBinding {
         binding,
         kind: DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         count: 1,
         stages: SHADER_STAGE_FRAGMENT,
         samplers: std::ptr::null(),
      }
   });
   let set_info = SetLayoutCreateInfo {
      s_type:   ty::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      next:     std::ptr::null(),
      flags:    0,
      count:    2,
      bindings: bindings.as_ptr(),
   };
   let mut set_layout = 0;
   // SAFETY: forwarded from the caller; `set_info` and `bindings` outlive the
   // call.
   let result = unsafe {
      create_set_layout(
         device,
         &raw const set_info,
         std::ptr::null(),
         &raw mut set_layout,
      )
   };
   if result != SUCCESS {
      return Err(format!("vkCreateDescriptorSetLayout failed ({result})"));
   }
   let range = PushConstantRange {
      stages: SHADER_STAGE_VERTEX | SHADER_STAGE_FRAGMENT,
      offset: 0,
      size:   PUSH_SIZE,
   };
   let sets = [set_layout, params_layout];
   const { assert!(SPIRV_PARAM_SET == 1) };
   let info = PipelineLayoutCreateInfo {
      s_type:         ty::PIPELINE_LAYOUT_CREATE_INFO,
      next:           std::ptr::null(),
      flags:          0,
      set_count:      2,
      sets:           sets.as_ptr(),
      constant_count: 1,
      constants:      &raw const range,
   };
   let mut layout = 0;
   // SAFETY: forwarded from the caller; `info` and all it points to outlive
   // the call.
   let result = unsafe { create(device, &raw const info, std::ptr::null(), &raw mut layout) };
   if result != SUCCESS {
      // SAFETY: as above; nothing uses it.
      unsafe { destroy_set_layout(device, set_layout, std::ptr::null()) };
      return Err(format!("vkCreatePipelineLayout failed ({result})"));
   }
   Ok((layout, set_layout))
}

/// The pipeline drawing the shader into `render_pass`: its `state` pass,
/// unblended, when `offscreen`.
///
/// # Safety
///
/// `device` is live, `next` its next layer, and `layout` and `render_pass`
/// its own.
#[expect(
   clippy::too_many_lines,
   reason = "one Vulkan pipeline description, field by field"
)]
unsafe fn create_pipeline(
   device: Handle,
   next: &Next,
   layout: u64,
   render_pass: u64,
   pass: WindowPass,
   bytecode: &Bytecode,
   offscreen: bool,
) -> Result<u64, String> {
   let fragment = if offscreen {
      bytecode
         .state_entry
         .as_deref()
         .ok_or("the shader has no state pass")?
   } else {
      &bytecode.fragment_entry
   };
   let (Some(create_module), Some(destroy_module), Some(create_pipelines)) = (
      next.create_shader_module,
      next.destroy_shader_module,
      next.create_pipelines,
   ) else {
      return Err("the driver has no vkCreateGraphicsPipelines".to_owned());
   };
   let module_info = ShaderModuleCreateInfo {
      s_type:    ty::SHADER_MODULE_CREATE_INFO,
      next:      std::ptr::null(),
      flags:     0,
      code_size: bytecode.words.len() * size_of::<u32>(),
      code:      bytecode.words.as_ptr(),
   };
   let mut module = 0;
   // SAFETY: forwarded from the caller; the words outlive the call.
   let result = unsafe {
      create_module(
         device,
         &raw const module_info,
         std::ptr::null(),
         &raw mut module,
      )
   };
   if result != SUCCESS {
      return Err(format!("vkCreateShaderModule failed ({result})"));
   }
   let stage = |stage, name: &CStr| {
      ShaderStage {
         s_type: ty::PIPELINE_SHADER_STAGE_CREATE_INFO,
         next: std::ptr::null(),
         flags: 0,
         stage,
         module,
         name: name.as_ptr(),
         specialization: std::ptr::null(),
      }
   };
   let stages = [
      stage(SHADER_STAGE_VERTEX, &bytecode.vertex_entry),
      stage(SHADER_STAGE_FRAGMENT, fragment),
   ];
   let vertex_input = VertexInputState {
      s_type:          ty::PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      next:            std::ptr::null(),
      flags:           0,
      binding_count:   0,
      bindings:        std::ptr::null(),
      attribute_count: 0,
      attributes:      std::ptr::null(),
   };
   let input_assembly = InputAssemblyState {
      s_type:            ty::PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      next:              std::ptr::null(),
      flags:             0,
      topology:          PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      primitive_restart: 0,
   };
   // wgpu set the viewport and scissor before beginning the pass.
   let viewport = ViewportState {
      s_type:         ty::PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      next:           std::ptr::null(),
      flags:          0,
      viewport_count: 1,
      viewports:      std::ptr::null(),
      scissor_count:  1,
      scissors:       std::ptr::null(),
   };
   // Fill, no culling: the triangle's winding flips with wgpu's viewport.
   let rasterization = RasterizationState {
      s_type:        ty::PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      next:          std::ptr::null(),
      flags:         0,
      depth_clamp:   0,
      discard:       0,
      polygon_mode:  0,
      cull_mode:     0,
      front_face:    0,
      depth_bias:    0,
      bias_constant: 0.0,
      bias_clamp:    0.0,
      bias_slope:    0.0,
      line_width:    1.0,
   };
   let multisample = MultisampleState {
      s_type:             ty::PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      next:               std::ptr::null(),
      flags:              0,
      samples:            pass.samples,
      sample_shading:     0,
      min_sample_shading: 0.0,
      sample_mask:        std::ptr::null(),
      alpha_to_coverage:  0,
      alpha_to_one:       0,
   };
   let no_stencil = || {
      StencilOpState {
         fail:         0,
         pass:         0,
         depth_fail:   0,
         compare:      0,
         compare_mask: 0,
         write_mask:   0,
         reference:    0,
      }
   };
   // The background sits under everything: no depth test or write.
   let depth_stencil = DepthStencilState {
      s_type:        ty::PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      next:          std::ptr::null(),
      flags:         0,
      depth_test:    0,
      depth_write:   0,
      depth_compare: 0,
      depth_bounds:  0,
      stencil_test:  0,
      front:         no_stencil(),
      back:          no_stencil(),
      min_bounds:    0.0,
      max_bounds:    1.0,
   };
   // Replaces the clear with the shader's color premultiplied by its alpha,
   // and that alpha, as on Windows. `state` writes its color as it is.
   let blend_attachment = ColorBlendAttachment {
      enable:     u32::from(!offscreen),
      src_color:  BLEND_FACTOR_SRC_ALPHA,
      dst_color:  BLEND_FACTOR_ZERO,
      color_op:   BLEND_OP_ADD,
      src_alpha:  BLEND_FACTOR_ONE,
      dst_alpha:  BLEND_FACTOR_ZERO,
      alpha_op:   BLEND_OP_ADD,
      write_mask: COLOR_WRITE_ALL,
   };
   let color_blend = ColorBlendState {
      s_type:           ty::PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      next:             std::ptr::null(),
      flags:            0,
      logic_op_enable:  0,
      logic_op:         0,
      attachment_count: 1,
      attachments:      &raw const blend_attachment,
      constants:        [0.0; 4],
   };
   let dynamic_states = [DYNAMIC_STATE_VIEWPORT, DYNAMIC_STATE_SCISSOR];
   let dynamic = DynamicState {
      s_type: ty::PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      next:   std::ptr::null(),
      flags:  0,
      count:  2,
      states: dynamic_states.as_ptr(),
   };
   let info = GraphicsPipelineCreateInfo {
      s_type: ty::GRAPHICS_PIPELINE_CREATE_INFO,
      next: std::ptr::null(),
      flags: 0,
      stage_count: 2,
      stages: stages.as_ptr(),
      vertex_input: &raw const vertex_input,
      input_assembly: &raw const input_assembly,
      tessellation: std::ptr::null(),
      viewport: &raw const viewport,
      rasterization: &raw const rasterization,
      multisample: &raw const multisample,
      depth_stencil: &raw const depth_stencil,
      color_blend: &raw const color_blend,
      dynamic: &raw const dynamic,
      layout,
      render_pass,
      subpass: 0,
      base_pipeline: 0,
      base_index: -1,
   };
   let mut pipeline = 0;
   // SAFETY: forwarded from the caller; every struct `info` points to
   // outlives the call.
   let result = unsafe {
      create_pipelines(
         device,
         0,
         1,
         &raw const info,
         std::ptr::null(),
         &raw mut pipeline,
      )
   };
   // SAFETY: a pipeline keeps what it needs from its module.
   unsafe { destroy_module(device, module, std::ptr::null()) };
   if result != SUCCESS {
      return Err(format!("vkCreateGraphicsPipelines failed ({result})"));
   }
   Ok(pipeline)
}

/// Destroys the pipelines retired long enough ago that no frame in flight
/// still draws with them. Under the lock, so their device can't be
/// destroyed meanwhile; destroying calls only down the chain.
fn bury(frame: u64) {
   for known in devices().iter_mut() {
      let device = std::ptr::with_exposed_provenance_mut::<c_void>(known.handle);
      let next = known.next;
      known.retired.retain(|&(pipeline, retired)| {
         if frame < retired + RETIRE_FRAMES {
            return true;
         }
         if let Some(destroy) = next.destroy_pipeline {
            // SAFETY: the layer created `pipeline` on `device`, which is
            // live while registered, and no recorded frame uses it anymore.
            unsafe { destroy(device, pipeline, std::ptr::null()) };
         }
         false
      });
      known.old_buffers.retain(|(buffer, retired)| {
         if frame < retired + RETIRE_FRAMES {
            return true;
         }
         // SAFETY: as above.
         unsafe { buffer.destroy(device, &next) };
         false
      });
      known.old_pictures.retain_mut(|(picture, retired)| {
         if frame < *retired + RETIRE_FRAMES {
            return true;
         }
         // SAFETY: as above.
         unsafe { picture.destroy(device, &next) };
         false
      });
      if let Some(picture) = known.picture.as_mut()
         && picture.staging != [0; 2]
         && frame >= picture.made + RETIRE_FRAMES
      {
         // SAFETY: as above; every frame that ran the upload is done.
         unsafe { picture.drop_staging(device, &next) };
      }
   }
}

/// Counts a window draw and buries what it can.
fn next_frame() -> u64 {
   let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
   bury(frame);
   frame
}

/// Marks a GPUI window draw on this thread for the layer. Returns false
/// when the layer isn't loaded, so there is nothing to draw with.
pub fn arm(_renderer: usize) -> bool {
   next_frame();
   if !LOADED.load(Ordering::Acquire) {
      cannot_draw(
         "Sunbird's Vulkan layer didn't load: Discord may be drawing with OpenGL, the Vulkan \
          loader may be too old, or SUNBIRD_VULKAN_LAYER is 0.",
      );
      return false;
   }
   ELSEWHERE.set(false);
   ARMED.set(true);
   true
}

/// Ends the draw [`arm`] marked, noting when no window pass went through the
/// layer. Draws of a popout don't count.
pub fn disarm() {
   if ARMED.replace(false)
      && !ELSEWHERE.replace(false)
      && MISSED.fetch_add(1, Ordering::Relaxed) == MISSED_LIMIT
      && !TOLD_MISSED.swap(true, Ordering::Relaxed)
   {
      let devices = devices();
      let count = |of: fn(&Device) -> usize| devices.iter().map(of).sum::<usize>();
      let (passes, images, views, framebuffers) = (
         count(|known| known.passes.len()),
         count(|known| known.images.len()),
         count(|known| known.views.len()),
         count(|known| known.framebuffers.len()),
      );
      let swapchains = devices
         .iter()
         .flat_map(|known| known.swapchains.iter().map(|swapchain| swapchain.extent))
         .collect::<Vec<_>>();
      drop(devices);
      warn!(
         "theme shader: GPUI's draws begin no pass into the main swapchain ({passes} passes, \
          swapchains {swapchains:?}, {images} images, {views} views, {framebuffers} \
          framebuffers), no background drawn"
      );
      cannot_draw("Sunbird's Vulkan layer can't find the pass that draws Discord's window.");
   }
}

/// Retires the pipelines of a theme that is gone. Called by renderer draws
/// while no theme has a background shader.
pub fn drop_pipeline() {
   let frame = next_frame();
   for known in devices().iter_mut() {
      if !known.pipelines.is_empty() {
         known.retire(frame, |_| false);
      }
      known.retire_feedback(frame);
      known.retire_picture(frame);
   }
}
