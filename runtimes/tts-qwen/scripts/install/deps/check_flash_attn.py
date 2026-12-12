"""Check the Qwen CUDA wheel against the image's Torch without requiring a GPU."""


def main() -> None:
    import torch

    # The base guard checks Torch and CUDA versions. The wheel also pins the C++ ABI.
    if torch.compiled_with_cxx11_abi():
        raise RuntimeError(
            "the Qwen FlashAttention wheel requires Torch with CXX11_ABI=0"
        )

    import flash_attn_2_cuda
    from flash_attn import __version__, flash_attn_func

    if not all(
        callable(fn)
        for fn in (flash_attn_func, flash_attn_2_cuda.fwd, flash_attn_2_cuda.bwd)
    ):
        raise RuntimeError("FlashAttention CUDA entry points are unavailable")
    print(
        f"verified flash-attn {__version__} with torch {torch.__version__} (CUDA {torch.version.cuda}, CXX11_ABI=0)"
    )


if __name__ == "__main__":
    main()
