"""MuJoCo 左臂数字孪生。仿真不会连接实机。"""
import argparse
from datetime import datetime
from pathlib import Path

from .cameras import DEFAULT_CAMERA_MASS_G


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    view = sub.add_parser("view", help="实时 3D 抓放与手动控制")
    batch = sub.add_parser("run", help="批量生成合成示教并评分")
    example = sub.add_parser("example", help="拟合两个简单策略并在独立种子上闭环比较")
    example.add_argument("--input", type=Path, required=True, help="--no-video 输出目录")
    example.add_argument("--output", type=Path, required=True, help="新评分目录")
    example.add_argument("--count", type=int, default=20, help="留出场景数")
    for command in (view, batch, example):
        command.add_argument("--seed", type=int, default=0, help="非负起始种子")
        command.add_argument("--arm-sim", type=Path, help="可选，指定另一份 Arm-Sim 模型根目录，默认使用本仓库")
        command.add_argument("--camera-mass-g", type=float, default=DEFAULT_CAMERA_MASS_G,
                             help="单台相机连支架和紧固件的质量，单位克，默认估计 %(default)g")
    batch.add_argument("--count", type=int, default=1, help="连续场景数")
    batch.add_argument("--output", type=Path, help="新输出目录，默认 output/twin-时间")
    batch.add_argument("--no-video", action="store_true", help="仅保存数值轨迹和评分，跳过渲染和 RAW")
    example.set_defaults(seed=100)
    args = parser.parse_args()
    if args.arm_sim:
        args.arm_sim = args.arm_sim.resolve()
    opts = dict(arm_sim=args.arm_sim, camera_mass_g=args.camera_mass_g)
    try:
        if args.mode == "view":
            from .live import view
            view(args.seed, **opts)
        elif args.mode == "example":
            from .example import compare
            compare(args.input, args.output, args.seed, args.count, **opts)
        else:
            from .batch import run
            dest = args.output or Path("output") / datetime.now().strftime("twin-%Y%m%d-%H%M%S")
            result = run(dest, args.seed, args.count, video=not args.no_video, **opts)
            print(f"成功 {result['successes']}/{args.count}   {dest.absolute()}")
            if result["successes"] != args.count:
                return 1
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
