export LD_LIBRARY_PATH=/home/robot/miniconda3/envs/him/lib:$LD_LIBRARY_PATH #共享库链接

-i https://pypi.tuna.tsinghua.edu.cn/simple

python pt2onnx.py --checkpoint   --output policy.onnx --device cpu --task lite3

续训
python legged_gym/legged_gym/scripts/train.py \
  --task lite3 \
  --resume \
  --experiment_name rough_lite3 \
  --run_name resume_lite3 \
  --load_run Dec02_09-38-30_ \
  --checkpoint 1500


python play.py --task=lite3 --load_run /home/root01/HIMLOCO_GO2/legged_gym/logs/rough_go2/Dec02_09-38-30_ --checkpoint 1900



调研一下当前codex竞品的情况

下一步计划
1、collision加上会避免脚以外的部位接触到台阶
2、现在步态基本上稳定了，后面主要是几点改进
    最新一版还是起脚抬的不够高，增大一下对应的权重，不太行加了之后后面训练曲线一落千丈
    feet_stumble现在是1.2，可以加到1.4试一试，看看磕碰现象会不会更加改善一些
    把楼梯高度测一下，高度15cm 深度25cm 
    追踪的权重是不是要给大一点
    torques 
    dof_vel  这俩权重后面应该给上上强度，但是也要防止加了权重腿软上不去楼梯的现象
    下面是重要改进，现在的问题是左右抬腿高度不太同步，一个高一个低，相差不大，但是能看出来，想办法给一些相关的奖励，比如对称这种，可以的
3、看看能不能在训练的好的模型上继续训练，请教一下

_reward_joint_deviation只限制膝盖或者小腿

Dec22_19-32-55_爬的顺脚抬的高转向不足