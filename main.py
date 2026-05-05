import argparse
import subprocess
import sys
from pathlib import Path


def get_examples(code_dir: Path):
    if not code_dir.exists() or not code_dir.is_dir():
        return []
    # Return a list of directory names in the code_dir (ignoring hidden folders and __pycache__)
    return sorted([d.name for d in code_dir.iterdir() if d.is_dir() and not d.name.startswith(('.', '__'))])


def interactive_selection(examples):
    if not examples:
        print("No examples found in the 'code' directory. Please create a folder with your RL code.")
        sys.exit(1)

    print("Available examples:")
    for i, example in enumerate(examples):
        print(f"  {i + 1}. {example}")

    while True:
        try:
            choice = input(f"Select an example (1-{len(examples)}) or enter its name: ").strip()
            if choice in examples:
                selected_example = choice
                break
            elif choice.isdigit() and 1 <= int(choice) <= len(examples):
                selected_example = examples[int(choice) - 1]
                break
            else:
                print("Invalid selection. Please try again.")
        except KeyboardInterrupt:
            sys.exit(0)

    modes = ["train", "play", "human"]
    print("\nAvailable run modes:")
    for i, mode in enumerate(modes):
        print(f"  {i + 1}. {mode}")

    while True:
        try:
            choice = input(f"Select a run mode (1-{len(modes)}) or enter its name: ").strip().lower()
            if choice in modes:
                selected_mode = choice
                break
            elif choice.isdigit() and 1 <= int(choice) <= len(modes):
                selected_mode = modes[int(choice) - 1]
                break
            else:
                print("Invalid selection. Please try again.")
        except KeyboardInterrupt:
            sys.exit(0)

    return selected_example, selected_mode


def run_example(code_dir: Path, example: str, mode: str):
    example_dir = code_dir / example
    main_script = example_dir / "main.py"

    if not main_script.exists():
        print(f"Error: Could not find main.py inside {example_dir}")
        print("Please ensure your example folder has a 'main.py' script to execute.")
        sys.exit(1)

    print(f"\n---> Running '{example}' in '{mode}' mode <---")
    try:
        # Execute the script using the current python interpreter, passing the mode as an argument
        subprocess.run([sys.executable, str(main_script), "--mode", mode], check=True)
    except subprocess.CalledProcessError as e:
        print(f"\nExecution failed: The script exited with code {e.returncode}")
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")


def main():
    parser = argparse.ArgumentParser(description="rllearn Example Runner")
    parser.add_argument("-e", "--example", type=str, help="Name of the example to run (folder name)")
    parser.add_argument("-m", "--mode", type=str, choices=["train", "play", "human"], help="Run mode (train, play, human)")
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    code_dir = base_dir / "code"

    examples = get_examples(code_dir)
    example = args.example
    mode = args.mode

    if example and example not in examples:
        print(f"Error: Example '{example}' not found in the 'code' directory.")
        sys.exit(1)

    # Fall back to interactive mode if both arguments aren't strictly provided
    if not example or not mode:
        example, mode = interactive_selection(examples)

    run_example(code_dir, example, mode)


if __name__ == "__main__":
    main()
