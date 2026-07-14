{
  description = "Flake for flash-attn2-oxide kernel";

  inputs = {
    kernel-builder.url = "path:/home/drbh/Projects/kernels";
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
