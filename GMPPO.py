import argparse
import glob
import os
import shutil
import subprocess
import sys

for _k in [k for k in os.environ if k.startswith("DIPGNOME_")]:
    del os.environ[_k]

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DECODING_DIR = os.path.join(REPO_ROOT, "decoding")
for _p in (REPO_ROOT, DECODING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decoding.GMP_Decoding_Main import main_entry as run_bippo_decoding


def resolve_tool(name, candidates=()):
    """Locate binary in repo vendor/ first, then fallback to system PATH."""
    for rel in candidates:
        full = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(full) and os.access(full, os.X_OK):
            return full
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required tool '{name}' not found in vendor/ or PATH.")


def expand_files(patterns):
    """Expand paths or glob wildcards into sorted concrete file paths."""
    files = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        if matched:
            files.extend(matched)
        elif os.path.isfile(pat):
            files.append(pat)
        else:
            raise FileNotFoundError(f"No files matched pattern: {pat}")
    return files


def run_cmd(cmd):
    print(f"[CMD] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def find_existing_file(directory, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(directory, pat)))
        if hits:
            return hits[0]
    return None


def run_yak_count(yak_bin, files, out_yak, threads):
    """Run yak count (-b37) with proper two-pass streaming over all parental files."""
    if len(files) == 1:
        run_cmd([yak_bin, "count", "-b37", f"-t{threads}", "-o", out_yak, files[0], files[0]])
    else:
        run_cmd(
            [
                "bash",
                "-c",
                'set -o pipefail; "$1" count -b37 -t"$2" -o "$3" <(gzip -cdf "${@:4}") <(gzip -cdf "${@:4}")',
                "_",
                yak_bin,
                str(threads),
                out_yak,
            ]
            + files
        )


def prepare_graph_inputs(read_files, pat_files, mat_files, out_dir, sample, threads, hifiasm_dir=None):
    """Step 1: Obtain unitig GFA and parental yak databases (reuse --hifiasm_dir if provided)."""
    yak_bin = resolve_tool("yak", ["vendor/yak/yak"])
    init_dir = os.path.join(out_dir, "hifiasm")
    os.makedirs(init_dir, exist_ok=True)

    pat_yak = find_existing_file(hifiasm_dir, ["*pat*.yak", "paternal.yak"]) if hifiasm_dir else None
    mat_yak = find_existing_file(hifiasm_dir, ["*mat*.yak", "maternal.yak"]) if hifiasm_dir else None

    if not pat_yak:
        pat_yak = os.path.join(init_dir, "pat.yak")
        if not os.path.isfile(pat_yak):
            print(f"Counting paternal k-mers ({len(pat_files)} files) with yak...")
            run_yak_count(yak_bin, pat_files, pat_yak, threads)
    else:
        print(f"Reusing existing paternal yak: {pat_yak}")

    if not mat_yak:
        mat_yak = os.path.join(init_dir, "mat.yak")
        if not os.path.isfile(mat_yak):
            print(f"Counting maternal k-mers ({len(mat_files)} files) with yak...")
            run_yak_count(yak_bin, mat_files, mat_yak, threads)
    else:
        print(f"Reusing existing maternal yak: {mat_yak}")

    gfa_file = None
    ec_reads = None
    if hifiasm_dir:
        gfa_file = find_existing_file(hifiasm_dir, ["*.dip.r_utg.gfa", "*.bp.r_utg.gfa", "*.bp.raw.r_utg.gfa", "*.r_utg.gfa"])
        ec_reads = find_existing_file(hifiasm_dir, ["*.ec.fa", "*.ec.fa.gz"])

    if gfa_file:
        print(f"Reusing existing Hifiasm GFA: {gfa_file}")
    else:
        hifiasm_bin = resolve_tool(
            "hifiasm",
            ["vendor/hifiasm/hifiasm", "vendor/hifiasm-0.18.8/hifiasm"],
        )
        asm_prefix = os.path.join(init_dir, sample)
        print(f"Generating initial assembly graph ({len(read_files)} HiFi files) with hifiasm...")
        run_cmd([hifiasm_bin, "-1", pat_yak, "-2", mat_yak, "--write-ec", "-o", asm_prefix, f"-t{threads}"] + read_files)
        gfa_file = (
            find_existing_file(
                init_dir,
                [f"{sample}.dip.r_utg.gfa", f"{sample}.bp.r_utg.gfa", f"{sample}.bp.raw.r_utg.gfa"],
            )
            or f"{asm_prefix}.dip.r_utg.gfa"
        )
        if os.path.isfile(f"{asm_prefix}.ec.fa"):
            ec_reads = f"{asm_prefix}.ec.fa"

    if not ec_reads:
        if len(read_files) == 1:
            ec_reads = read_files[0]
        else:
            merged_reads = os.path.join(init_dir, f"{sample}_hifi_merged.fq.gz")
            if not os.path.isfile(merged_reads):
                print(f"Concatenating {len(read_files)} HiFi files into {merged_reads}...")
                with open(merged_reads, "wb") as wfd:
                    for rf in read_files:
                        with open(rf, "rb") as rfd:
                            shutil.copyfileobj(rfd, wfd)
            ec_reads = merged_reads

    return gfa_file, ec_reads, pat_yak, mat_yak


def to_dgl_and_nx(gfa_file, reads_file, pat_yak, mat_yak, dataset_dir, sample, threads):
    """Step 2: Convert GFA + parental k-mers into DGL/NetworkX assembly graphs."""
    for sub in ("dgl_graphs", "nx_utg_graphs", "reduced_reads", "gfa_graphs", "full_reads"):
        os.makedirs(os.path.join(dataset_dir, sub), exist_ok=True)

    parts = sample.rsplit("_", 2)
    if len(parts) == 3 and parts[2].isdigit():
        species, chrom = parts[0], parts[1]
    else:
        species, chrom = sample, "full"

    gfa_link = os.path.join(dataset_dir, "gfa_graphs", f"{sample}.gfa")
    if os.path.lexists(gfa_link):
        os.remove(gfa_link)
    os.symlink(os.path.abspath(gfa_file), gfa_link)

    fq_gz_dst = os.path.join(dataset_dir, "full_reads", f"{sample}.fastq.gz")
    if not os.path.exists(fq_gz_dst):
        if reads_file and os.path.isfile(reads_file):
            with open(reads_file, "rb") as rf:
                magic = rf.read(2)
            if magic == b"\x1f\x8b":
                if os.path.lexists(fq_gz_dst):
                    os.remove(fq_gz_dst)
                os.symlink(os.path.abspath(reads_file), fq_gz_dst)
            else:
                import gzip
                print(f"Preparing gzipped FASTQ at {fq_gz_dst} from {reads_file}...")
                with open(reads_file, "r") as fin, gzip.open(fq_gz_dst, "wt", compresslevel=1) as fout:
                    first_char = fin.read(1)
                    fin.seek(0)
                    if first_char == ">":
                        header, seq_chunks = None, []
                        for line in fin:
                            line = line.strip()
                            if not line:
                                continue
                            if line.startswith(">"):
                                if header is not None:
                                    seq = "".join(seq_chunks)
                                    fout.write(f"@{header}\n{seq}\n+\n{'I' * len(seq)}\n")
                                header = line[1:]
                                seq_chunks = []
                            else:
                                seq_chunks.append(line)
                        if header is not None:
                            seq = "".join(seq_chunks)
                            fout.write(f"@{header}\n{seq}\n+\n{'I' * len(seq)}\n")
                    else:
                        shutil.copyfileobj(fin, fout)

    work_root = os.path.dirname(os.path.abspath(dataset_dir))
    ref_root = os.path.join(work_root, "reference_root")
    sp_ref = os.path.join(ref_root, species)
    os.makedirs(sp_ref, exist_ok=True)
    for yname, ysrc in (("pat.yak", pat_yak), ("mat.yak", mat_yak)):
        if ysrc and os.path.isfile(ysrc):
            ylink = os.path.join(sp_ref, yname)
            if os.path.lexists(ylink):
                os.remove(ylink)
            os.symlink(os.path.abspath(ysrc), ylink)

    centro_yml = os.path.join(work_root, "centromere_empty.yml")
    with open(centro_yml, "w") as cf:
        cf.write("{}\n")

    tmp_hifi = os.path.join(work_root, "tmp_hifiasm")
    os.makedirs(tmp_hifi, exist_ok=True)

    def _resolve_tool_dir(tool_name, env_var, fallbacks=()):
        env_val = os.environ.get(env_var)
        if env_val and os.path.exists(env_val):
            return os.path.dirname(env_val) if os.path.isfile(env_val) else env_val
        which_path = shutil.which(tool_name)
        if which_path:
            return os.path.dirname(os.path.realpath(which_path))
        for fb in fallbacks:
            p = os.path.join(REPO_ROOT, fb)
            if os.path.isdir(p):
                return p
            if os.path.isfile(p):
                return os.path.dirname(p)
        raise FileNotFoundError(
            f"Cannot find `{tool_name}` in PATH. Please install it or set ${env_var}."
        )

    hifiasm_dir = _resolve_tool_dir("hifiasm", "HIFIASM_DIR", ("vendor/hifiasm", "tools/hifiasm"))
    yak_dir = _resolve_tool_dir("yak", "YAK_DIR", ("vendor/yak", "tools/yak"))

    gen_yml = os.path.join(work_root, f"{sample}_gen.yml")
    with open(gen_yml, "w") as gf:
        gf.write(f"""paths:
  sample_profile: hg002hifi
  pbsim_path: /tmp
  hifiasm_path: {hifiasm_dir}
  hifiasm_dump: {tmp_hifi}
  yak_path: {yak_dir}
  centromere_coords: {centro_yml}
gen_config:
  depth: 20
  threads: {threads}
  assembler: hifiasm
  diploid: True
  real: True
gen_steps:
  sample_reads: False
  create_graphs: False
  parse_gfa: True
  full_2_utg: True
  create_yak: True
  diploid_features: True
  ground_truth: False
  ml_graphs: True

training:
  {species}.{chrom}: 1

validation:
""")

    builder = os.path.join(REPO_ROOT, "data_gen", "GMP_Unitig_Produced.py")
    run_cmd([
        sys.executable,
        builder,
        "--ref", ref_root,
        "--data_path", dataset_dir,
        "--config", gen_yml,
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GMPPO: End-to-End Diploid Genome Assembly Pipeline"
    )
    parser.add_argument("--reads", nargs="+", type=str, help="Child HiFi reads path(s) or glob pattern")
    parser.add_argument("--pat_reads", nargs="+", type=str, help="Paternal reads path(s) or glob pattern")
    parser.add_argument("--mat_reads", nargs="+", type=str, help="Maternal reads path(s) or glob pattern")
    parser.add_argument("--hifiasm_dir", type=str, default=None, help="Existing Hifiasm output directory to reuse GFA/yak")
    parser.add_argument("--dataset_dir", type=str, default=None, help="Pre-built dataset directory (with dgl_graphs & nx_utg_graphs)")
    parser.add_argument("--out", type=str, default=".", help="Output directory")
    parser.add_argument("--sample", type=str, default="sample_0", help="Sample base filename")
    parser.add_argument("--threads", type=int, default=32, help="Number of CPU threads")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device for dual-branch & PPO inference")
    parser.add_argument(
        "--model",
        type=str,
        default=os.path.join(REPO_ROOT, "model_weights/GAM_edge4d_full32_best.pt"),
        help="Trained dual-branch model checkpoint path",
    )
    parser.add_argument(
        "--strategy_config",
        type=str,
        default=os.path.join(REPO_ROOT, "decoding/GMP_Decode_Config.yml"),
        help="Decoding strategy YAML path",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(REPO_ROOT, "configs/config.yml"),
        help="Model configuration YAML path",
    )
    parser.add_argument("--strategy", type=str, default="ppo", choices=["ppo"], help="Decoding strategy (ppo)")
    parser.add_argument(
        "--skip_graph_build",
        action="store_true",
        help="Skip yak/hifiasm/to_dgl if --dataset_dir (or --out/dataset) already has dgl_graphs & nx_utg_graphs",
    )
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    dataset_dir = os.path.abspath(args.dataset_dir) if args.dataset_dir else os.path.join(out, "dataset")
    result_dir = os.path.join(out, "assembly")
    os.makedirs(result_dir, exist_ok=True)

    if not args.skip_graph_build:
        if not args.hifiasm_dir and not (args.reads and args.pat_reads and args.mat_reads):
            parser.error("--reads, --pat_reads, and --mat_reads are required unless --skip_graph_build or --hifiasm_dir is set.")
        read_files = expand_files(args.reads) if args.reads else []
        pat_files = expand_files(args.pat_reads) if args.pat_reads else []
        mat_files = expand_files(args.mat_reads) if args.mat_reads else []

        gfa_file, ec_reads, pat_yak, mat_yak = prepare_graph_inputs(
            read_files, pat_files, mat_files, out, args.sample, args.threads, hifiasm_dir=args.hifiasm_dir
        )
        print("Converting assembly graph to DGL & NetworkX...")
        to_dgl_and_nx(gfa_file, ec_reads, pat_yak, mat_yak, dataset_dir, args.sample, args.threads)

    print("Running dual-branch edge scoring & BC+PPO haplotype decoding...")
    run_bippo_decoding([
        "--model", args.model,
        "--config", args.config,
        "--strategy_config", args.strategy_config,
        "--dataset", dataset_dir,
        "--filename", args.sample,
        "--strategy", args.strategy,
        "--device", args.device,
        "--ass_out_dir", result_dir,
        "--skip_synthetic_eval",
    ])

    print("\nDone!")
    print(f"Paternal assembly saved in: {os.path.join(result_dir, 'hap1.fasta')}")
    print(f"Maternal assembly saved in: {os.path.join(result_dir, 'hap2.fasta')}")
    print("Thank you for using GMP!")
