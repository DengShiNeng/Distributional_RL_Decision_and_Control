import sys
sys.path.insert(0,"../")
import env_visualizer

if __name__ == "__main__":
    dir = "/home/cheng/dsn/Distributional_RL_Decision_and_Control/train_RL_agents/training_data/training_2026-11-22-16-53-05/seed_0/"
    eval_configs = "eval_configs.json"
    evaluations = "eval_step_6000000.npz"

    ev = env_visualizer.EnvVisualizer()

    eval_id = 0
    episode_id = 1

    colors = ['r','g','b','y','gray','tab:orange']
    ev.load_eval_config_and_episode(dir+eval_configs,dir+evaluations)
    ev.play_eval_episode(eval_id,episode_id,colors)