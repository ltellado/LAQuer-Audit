"""
Environment Bootstrapping and Utility Module.

Provides the `LAQuerBootstrap` class with static methods to:
1. Detect runtime environment (local VS Code / terminal vs. Google Colab).
2. Resolve repository root paths dynamically across platforms.
3. Automatically clone and pin the baseline LAQuer repository if missing.
4. Retrieve OpenAI API credentials from environment variables or Colab
   Secrets (`userdata`).
5. Select the best available PyTorch compute device (CUDA, MPS, CPU).
"""

import os
import subprocess
import sys
import torch


class LAQuerBootstrap:
    """
    Utility class for environment bootstrapping, path resolution,
    credential discovery, and compute device management.
    """

    @staticmethod
    def is_colab():
        """
        Check if current runtime is a Google Colab notebook instance.

        Output:
            bool: True if executing inside Google Colab, False otherwise.
        """
        return "google.colab" in sys.modules

    @staticmethod
    def get_repo_root():
        """
        Resolve the absolute path to the repository root directory.

        Output:
            str: Absolute path to the repository root.
        """
        return os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        )

    @staticmethod
    def get_openai_api_key(prompt_if_missing=False):
        """
        Retrieve OpenAI API key from environment variables or Colab Secrets.

        Params:
            prompt_if_missing (bool): Whether to prompt user if key missing.

        Output:
            str or None: Retrieved API key string, or None if unavailable.
        """
        key = os.environ.get("OPENAI_API_KEY")
        if key and key.strip():
            return key.strip()

        if LAQuerBootstrap.is_colab():
            try:
                from google.colab import userdata # type: ignore

                key = userdata.get("OPENAI_API_KEY")
                if key and key.strip():
                    os.environ["OPENAI_API_KEY"] = key.strip()
                    return key.strip()
            except Exception:
                pass

        if prompt_if_missing:
            import getpass

            key = getpass.getpass("Enter your OPENAI_API_KEY: ").strip()
            if key:
                os.environ["OPENAI_API_KEY"] = key
                return key

        return None

    @staticmethod
    def bootstrap_environment():
        """
        Ensure runtime directories, baseline submodules, and paths are ready.

        Verifies that:
        1. The upstream eranhirs/LAQuer baseline is present at commit a4affb2.
        2. Repository root and src/ directories are present in sys.path.
        3. Scratch and output directories (results/, cache/) exist.
        4. OPENAI_API_KEY is detected or loaded into the active environment.

        Output:
            str: Resolved absolute path to the repository root directory.
        """
        repo_dir = LAQuerBootstrap.get_repo_root()

        # 1. Ensure upstream baseline submodule is pinned
        laquer_dir = os.path.join(repo_dir, "LAQuer")
        if not os.path.exists(laquer_dir):
            print("Bootstrapping: Pinning baseline LAQuer repository...")
            subprocess.run(
                [
                    "git",
                    "clone",
                    "https://github.com/eranhirs/LAQuer.git",
                    laquer_dir,
                ],
                check=True,
            )
            subprocess.run(
                ["git", "checkout", "a4affb2f39e781463a7d16cddc8baea2d162d314"],
                cwd=laquer_dir,
                check=True,
            )

        # 2. Add repo root and src/ to sys.path
        src_dir = os.path.join(repo_dir, "src")
        for p in (repo_dir, src_dir):
            if p not in sys.path:
                sys.path.insert(0, p)

        # 3. Create required runtime directories
        os.makedirs(os.path.join(repo_dir, "results"), exist_ok=True)
        os.makedirs(os.path.join(repo_dir, "cache"), exist_ok=True)

        # 4. Resolve credentials
        LAQuerBootstrap.get_openai_api_key()

        return repo_dir

    @staticmethod
    def resolve_device():
        """
        Select best available PyTorch device across CUDA, MPS, and CPU.

        Output:
            torch.device: Configured torch device.
        """
        if torch.cuda.is_available():
            return torch.device("cuda")
        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")
        return torch.device("cpu")


if __name__ == "__main__":
    print("=== [Unit Test] LAQuerBootstrap ===")

    is_cloud = LAQuerBootstrap.is_colab()
    print("Is Google Colab:  " + str(is_cloud))

    root = LAQuerBootstrap.bootstrap_environment()
    print("Repository Root:  " + root)

    device = LAQuerBootstrap.resolve_device()
    print("PyTorch Device:   " + str(device))

    has_key = bool(LAQuerBootstrap.get_openai_api_key())
    print("API Key Detected: " + str(has_key))

    assert os.path.exists(root), "Repository root must exist."
    print("\n✓ Unit test passed for LAQuerBootstrap!\n")