"""Precompute and cache OpenCV DIS flows for accelerated Colab T4 training."""

from flowbench.cli import cache_dis_flows_cli

if __name__ == "__main__":
    cache_dis_flows_cli()
