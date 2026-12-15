import os
import subprocess


def install_external_tools():
    """Compile and install external bioinformatics tools into vendor/."""
    save_dir = "vendor"
    os.makedirs(save_dir, exist_ok=True)

    hifiasm_dir = os.path.join(save_dir, "hifiasm")
    if os.path.isfile(os.path.join(hifiasm_dir, "hifiasm")):
        print("\nFound hifiasm! Skipping installation...")
    else:
        print("\nInstalling hifiasm (v0.25.0)...")
        try:
            subprocess.run(
                [
                    "git", "clone",
                    "https://github.com/chhylp123/hifiasm.git",
                    "--branch", "0.25.0",
                    "--single-branch",
                    "hifiasm",
                ],
                cwd=save_dir,
                check=True,
            )
            subprocess.run(["make"], cwd=hifiasm_dir, check=True)
            print("hifiasm installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install hifiasm: {e}")

    yak_dir = os.path.join(save_dir, "yak")
    if os.path.isfile(os.path.join(yak_dir, "yak")):
        print("\nFound yak! Skipping installation...")
    else:
        print("\nInstalling yak...")
        try:
            subprocess.run(
                ["git", "clone", "https://github.com/lh3/yak.git", "yak"],
                cwd=save_dir,
                check=True,
            )
            subprocess.run(["make"], cwd=yak_dir, check=True)
            print("yak installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install yak: {e}")

    pbsim_dir = os.path.join(save_dir, "pbsim3")
    if os.path.isfile(os.path.join(pbsim_dir, "src", "pbsim")):
        print("\nFound PBSIM3! Skipping installation...")
    else:
        print("\nInstalling PBSIM3...")
        try:
            subprocess.run(
                ["git", "clone", "https://github.com/yukiteruono/pbsim3.git", "pbsim3"],
                cwd=save_dir,
                check=True,
            )
            subprocess.run("./configure && make", shell=True, cwd=pbsim_dir, check=True)
            print("PBSIM3 installed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install PBSIM3: {e}")


def install():
    print("=== GMPPO External Tools Installation ===")
    print("Prerequisites: git, make, gcc/g++")
    install_external_tools()
    print("\n=== External Tools Installation Complete ===")


if __name__ == "__main__":
    install()
