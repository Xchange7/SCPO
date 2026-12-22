"""Forward Hydra arguments to verl. The patch installs SCPO inside TaskRunner."""
from __future__ import annotations


def main() -> None:
    from verl.trainer.main_ppo import main as verl_main
    verl_main()


if __name__ == "__main__":
    main()
