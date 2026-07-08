import subprocess
import sys


def run_script(script_name):
    print(f"\nRunning {script_name}...")
    result = subprocess.run([sys.executable, script_name])

    if result.returncode != 0:
        print(f"Error while running {script_name}")
        sys.exit(1)


def main():
    run_script("src/train_model.py")
    run_script("src/forecast.py")
    run_script("src/anomaly.py")

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()