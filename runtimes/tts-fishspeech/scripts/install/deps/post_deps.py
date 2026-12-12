"""Touch FishSpeech .project-root marker and verify installed dependency versions."""

from importlib.metadata import distribution
from pathlib import Path


def main() -> int:
    # The upstream wheel omits the repository marker required by its DAC module's
    # pyrootutils.setup_root() call. The packaged configs live under this root.
    package_root = Path(distribution("fish-speech").locate_file("fish_speech"))
    (package_root / ".project-root").touch()

    import audiotools
    import dac  # noqa: F401
    import fish_speech  # noqa: F401
    import torch
    import transformers
    from fish_speech.inference_engine import TTSInferenceEngine  # noqa: F401
    from fish_speech.models.dac.inference import load_model as load_decoder_model  # noqa: F401
    from fish_speech.models.text2semantic.fish_omni.generate import (  # noqa: F401
        resolve_drama3_devices,
        resolve_drama3_dtype,
    )
    from fish_speech.models.text2semantic.fish_omni.model import (  # noqa: F401
        is_fish_omni_checkpoint,
    )
    from fish_speech.models.text2semantic.inference import (  # noqa: F401
        launch_thread_safe_queue,
        load_codec_model,
        resolve_codec_path,
    )
    from google.protobuf import __version__ as protobuf_version

    major, minor = (int(part) for part in protobuf_version.split(".")[:2])
    assert torch.__version__.startswith("2.8.0"), f"unexpected torch version: {torch.__version__}"
    assert (4, 25) <= (major, minor) < (5, 0), f"unexpected protobuf version: {protobuf_version}"
    assert audiotools.__version__ == "0.7.4", f"unexpected audiotools version: {audiotools.__version__}"
    assert transformers.__version__ == "5.19.0", f"unexpected transformers version: {transformers.__version__}"
    print(
        f"verified FishSpeech 3.0 imports with torch {torch.__version__}, "
        f"transformers {transformers.__version__}, protobuf {protobuf_version}, "
        f"and audiotools {audiotools.__version__}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
