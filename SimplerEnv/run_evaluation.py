import os
import time
import subprocess
import argparse
from multiprocessing import Process

# GPU memory usage threshold
MEMORY_THRESHOLD_MB = 5000


def get_gpu_memory_usage():
    """Get GPU memory usage per GPU (in MB)"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True
        )
        memory_usages = result.stdout.strip().split('\n')
        return [int(usage) for usage in memory_usages]
    except subprocess.CalledProcessError as e:
        print(f"Error executing nvidia-smi: {e}")
        return []


def execute_command_on_gpu(cmd, gpu_index):
    """Run the command on the specified GPU"""
    print(f"Executing command on GPU {gpu_index}: {cmd}")
    os.system(f"CUDA_VISIBLE_DEVICES={gpu_index} {cmd}")


def monitor_and_execute(commands, allowed_gpus):
    """Continuously monitor GPU and execute commands when idle"""
    command_index = 0
    while command_index < len(commands):
        memory_usages = get_gpu_memory_usage()

        for gpu_index, memory_usage in enumerate(memory_usages):
            if gpu_index in allowed_gpus and memory_usage < MEMORY_THRESHOLD_MB:

                # Execute commands on the detected idle GPUs and start new processes
                if command_index < len(commands):
                    cmd = commands[command_index]
                    process = Process(target=execute_command_on_gpu, args=(cmd, gpu_index,))
                    process.start()
                    command_index += 1

                    time.sleep(20)
                else:
                    break

        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-dispatch tasks to idle GPUs.")
    parser.add_argument(
        "--gpus",
        type=str,
        required=True,
        help="Comma-separated list of allowed GPU indices, e.g., '0,3,4,5'"
    )

    parser.add_argument("--ckpt_path", type=str,
                        default="your ckpt path",
                        help="Path to the action VAE model")

    parser.add_argument("--img_encoder_path", type=str, default="your siglip-so400m-patch14-224 path", help="Path to the image encoder")
    parser.add_argument("--head_num", type=int, default=8, help="Number of heads")
    parser.add_argument("--codebook_size", type=int, default=4096, help="Codebook size")
    parser.add_argument("--codebook_num", type=int, default=32, help="Number of codebooks")
    parser.add_argument("--expert_num", type=int, default=4, help="Number of experts")


    args = parser.parse_args()

    allowed_gpus = [int(g.strip()) for g in args.gpus.split(",")]
    print(f"Monitoring allowed GPUs: {allowed_gpus}")

    cmd_base = ("bash scripts/run_baselines.sh {task_name} {model_name} {model_path} {action_vae_path} {img_encoder_path}"
                " {head_num} {codebook_size} {codebook_num} {expert_num}")

    task_names = [
        "bridge_0.sh",
        "bridge_1.sh",
        "bridge_2.sh",
        "bridge_3.sh"
    ]

    cmds_all = []



    model_name = args.ckpt_path.split("/")[-1]

    action_vae_path = os.path.join(args.ckpt_path, "trained_vqvae_199.pt")
    vla_path = os.path.join(args.ckpt_path, "vla_weights")

    for idx, task_name in enumerate(task_names):

        cur_cmd = cmd_base.format(task_name=task_name, model_name=model_name, model_path=vla_path,
                                  action_vae_path=action_vae_path, img_encoder_path=args.img_encoder_path,
                                  head_num=args.head_num, codebook_size=args.codebook_size, codebook_num=args.codebook_num,
                                  expert_num=args.expert_num)
        cmds_all.append(cur_cmd)

    for cmd in cmds_all:
        print(cmd)

    monitor_and_execute(cmds_all, allowed_gpus)
