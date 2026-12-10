import os
import argparse
import itertools
from multiprocessing import Pool
import json
from datetime import datetime
from marinenav_env.envs.ego_traffic_env import EgoTrafficEnv
from policy.agent import Agent
from policy.trainer import Trainer

parser = argparse.ArgumentParser(description="Train one learner against straight-line traffic ships")

parser.add_argument(
    "-C",
    "--config-file",
    dest="config_file",
    type=open,
    required=True,
    help="configuration file for training parameters",
)
parser.add_argument(
    "-P",
    "--num-procs",
    dest="num_procs",
    type=int,
    default=1,
    help="number of subprocess workers to use for trial parallelization",
)
parser.add_argument(
    "-D",
    "--device",
    dest="device",
    type=str,
    default="cpu",
    help="device to run all subprocesses, could only specify 1 device in each run"
)

def trial_params(params):
    if isinstance(params,(str,int,float)):
        return [params]
    elif isinstance(params,list):
        return params
    elif isinstance(params, dict):
        keys, vals = zip(*params.items())
        mix_vals = []
        for val in vals:
            val = trial_params(val)
            mix_vals.append(val)
        return [dict(zip(keys, mix_val)) for mix_val in itertools.product(*mix_vals)]
    else:
        raise TypeError("Parameter type is incorrect.")

def params_dashboard(params):
    print("\n====== Ego + straight traffic ======\n")
    print("num_robots in the schedule counts the learner plus traffic ships.")
    print("Only robot 0 learns. The others shuttle on a straight line.\n")
    print("seed: ",params["seed"])
    print("total_timesteps: ",params["total_timesteps"])
    print("eval_freq: ",params["eval_freq"])
    print("imitation_learning: ",params["imitation_learning"])
    print("agent_type: ",params["agent_type"])
    print("\n")

def run_trial(device,params):
    exp_dir = os.path.join(params["save_dir"],
                           "training_"+params["training_time"],
                           "seed_"+str(params["seed"]))
    os.makedirs(exp_dir)

    param_file = os.path.join(exp_dir,"trial_config.json")
    with open(param_file, 'w+') as outfile:
        json.dump(params, outfile)

    train_env = EgoTrafficEnv(seed=params["seed"],schedule=params["training_schedule"])
    eval_env = EgoTrafficEnv(seed=253,is_eval_env=True)

    rl_agent = Agent(device=device,seed=params["seed"]+100,agent_type=params["agent_type"],
                     lyapunov=params.get("lyapunov"))

    if "load_model" in params:
        rl_agent.load_model(params["load_model"],device)

    trainer = Trainer(train_env=train_env,
                    eval_env=eval_env,
                    eval_schedule=params["eval_schedule"],
                    rl_agent=rl_agent,
                    imitation=params["imitation_learning"],
                    il_agent=None
                    )

    trainer.save_eval_config(exp_dir)

    trainer.learn(total_timesteps=params["total_timesteps"],
                  eval_freq=params["eval_freq"],
                  eval_log_path=exp_dir)

if __name__ == "__main__":
    args = parser.parse_args()
    params = json.load(args.config_file)
    params_dashboard(params)
    training_schedule = params.pop("training_schedule")
    eval_schedule = params.pop("eval_schedule")

    trial_param_list = trial_params(params)

    dt = datetime.now()
    timestamp = dt.strftime("%Y-%m-%d-%H-%M-%S")

    if args.num_procs == 1:
        for param in trial_param_list:
            param["training_time"]=timestamp
            param["training_schedule"]=training_schedule
            param["eval_schedule"]=eval_schedule

            run_trial(args.device,param)
    else:
        with Pool(processes=args.num_procs) as pool:
            for param in trial_param_list:
                param["training_time"]=timestamp
                param["training_schedule"]=training_schedule
                param["eval_schedule"]=eval_schedule

                pool.apply_async(run_trial,(args.device,param))

            pool.close()
            pool.join()
