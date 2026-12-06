# Third-party notices

Torobi is MIT (see [`../LICENSE`](../LICENSE)). A platform gem carries
compiled code that is not Torobi's, so it carries these notices with it.

The `arm64-darwin` gem links MLX's compiled code into `torobi.bundle`. The
binding also follows `mlx-rs`'s API and takes a few small pieces from it,
so its notice is here too:

| file | what | licence | holder |
|---|---|---|---|
| `MLX.txt` | MLX, the library itself | MIT | Apple Inc. (ml-explore) |
| `mlx-c.txt` | mlx-c, the C API the engine binds | MIT | ml-explore |
| `gguflib.txt` | gguflib, which MLX vendors | MIT | Georgi Gerganov |
| `mlx-rs.txt` | the binding's reference, not a dependency | MIT | Minghua Wu, David Chavez |

Both gems also compile in the Rust crates the extension depends on:
wgpu, naga and the Vulkan bindings in the `x86_64-linux` gem, which is the
wgpu backend and carries no MLX, and a smaller set (magnus, serde, anyhow
and the like) in both. Their notices are generated from `Cargo.lock`, one
file per gem, each crate with its licence and its own licence files:

| file | what |
|---|---|
| `rust-x86_64-linux.txt` | the crates of the Linux gem (the wgpu backend) |
| `rust-arm64-darwin.txt` | the crates of the Apple Silicon gem (the MLX backend) |

Where a crate offers MIT among its licences, Torobi takes MIT and carries
that text. `ruby script/rust_notices.rb` (`rake licenses:write`) writes
them, and `rake` fails when `Cargo.lock` has moved and they have not.

`docs/vendoring.md` is the long form: where each came from, and what a
redistributor owes.
