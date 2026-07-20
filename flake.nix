{
  description = "Flake for flash-attn2-oxide kernel";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels/support-rust-kernels";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
