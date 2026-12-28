"""python -m autopilot develop | final | report | all"""
import argparse
import logging


def main() -> None:
    parser = argparse.ArgumentParser(prog="autopilot", description=__doc__)
    parser.add_argument("step", choices=["develop", "final", "report", "all"], help="develop: tune on training and validation tickets (about 8 minutes). "
                        "final: score the test tickets with the frozen choices (about 5 minutes). report: tables and figures. all: the three in order.")
    step = parser.parse_args().step
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    from . import report, study
    for name, run in (("develop", study.develop), ("final", study.final), ("report", report.build)):
        if step in (name, "all"):
            run()


if __name__ == "__main__":
    main()
