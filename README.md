# Sunbird plugins

Larger [Sunbird](https://github.com/sunbird-tools/sunbird) plugins, built here and shipped through the official catalog.

| Plugin | Description |
|---|---|
| [`fakenitro`](fakenitro) | Unlocks Nitro stream quality, themes and app icons, sends custom emojis and stickers as links, and renders fake emojis, stickers, and GIFs as real ones |
| [`gif-provider-switcher`](gif-provider-switcher) | Searches GIFs on Tenor, Giphy, or Klipy |
| [`keyword-notify`](keyword-notify) | Notifies you when someone says one of your keywords or regexes in the servers you pick |
| [`message-logger`](message-logger) | Keeps deleted messages and edit history |
| [`permissions-viewer`](permissions-viewer) | Shows someone's roles and permissions on a server and in a channel |
| [`platform-indicators`](platform-indicators) | Shows which devices people are online from: desktop, mobile, web or console |
| [`relationship-notifier`](relationship-notifier) | Notifies you when you lose a friend, a friend request, a server or a group |
| [`reviewdb`](reviewdb) | Adds a ReviewDB tab to user profiles |

## Building

Needs the toolchain in `rust-toolchain.toml`, binaryen's `wasm-opt`, and `plugin-pack` from the sunbird commit pinned in `Cargo.toml`:

```sh
cargo install --locked --git https://github.com/sunbird-tools/sunbird --rev <rev> plugin-pack
plugin-pack */ --out dist
```

`plugin-pack` builds every plugin into `dist/<name>.wasm`, the component Sunbird loads. Install one in Sunbird through Plugins, Install from file.

## Releasing

Push a `v*` tag. CI builds every plugin and attaches the `.wasm` files plus an `external.json` with each one's URL and sha256. Copy those entries into sunbird's `web/external.json` and send that change for review; the next site deploy ships the new versions to every client.

Bump the SDK by changing `rev` in `Cargo.toml` and running `cargo update -p sunbird-sdk`.
