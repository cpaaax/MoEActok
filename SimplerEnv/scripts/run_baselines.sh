tasks=("$1")

model_name="$2"
ckpts=(
  "$3"
)
action_vae_path="$4"
img_encoder_path="$5"

head_num="$6"
codebook_size="$7"
codebook_num="$8"
expert_num="$9"

action_ensemble_temp=-0.8
for ckpt_path in ${ckpts[@]}; do
  base_dir=$(dirname $ckpt_path)

  # evaluation in simulator
  # logging_dir=$base_dir/simpler_env/$(basename $ckpt_path)${action_ensemble_temp}
  logging_dir=results/$(basename $model_name)${action_ensemble_temp}
  mkdir -p $logging_dir
  for i in ${!tasks[@]}; do
    task=${tasks[$i]}
    echo "🚀 running $task ..."
    device=0

    session_name=CUDA${device}-$(basename $logging_dir)-${task}
    bash scripts/$task $ckpt_path $model_name  $action_ensemble_temp $logging_dir $device $action_vae_path $img_encoder_path $head_num  $codebook_size  $codebook_num  $expert_num
  done

  # statistics evalution results
  echo "🚀 all tasks DONE! Calculating metrics..."
  python tools/calc_metrics_evaluation_videos.py \
    --log-dir-root $logging_dir \
    >>$logging_dir/total.metrics
done
