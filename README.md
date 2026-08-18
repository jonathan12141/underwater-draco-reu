# Underwater Communication-Aware DRACo-SLAM Experiments

This repository contains the experiment and analysis code developed for an Oregon State University REU project studying how realistic underwater acoustic communication loss affects collaborative multi-robot SLAM.

## Project Overview

The project connects three main components:

- **HoloOcean** provides simulated underwater robot geometry and inter-robot distance measurements.
- **BYU acoustic modem data** is used to construct a distance-dependent packet-delivery model.
- **DRACo-SLAM2** provides the collaborative multi-robot SLAM system.

The primary experiment replaces ideal inter-robot graph sharing with a BYU-informed communication model and measures how communication degradation affects collaborative loop closures, graph merging, and local robot trajectory accuracy.

## Repository Structure

### `communication_model.py`

Implements the communication layer used by the experiments.

Responsibilities include:

- Loading the BYU-derived distance/delivery model.
- Loading HoloOcean inter-robot distance measurements.
- Building balanced distance schedules.
- Applying ideal, distance-dependent, or fixed-probability graph delivery.
- Patching `Robot.receive_graph_from_neighbor` without modifying DRACo-SLAM2 source files.

### `collaboration_metrics.py`

Runs an instrumented DRACo-SLAM condition and records collaboration activity.

Metrics include:

- Graph exchanges.
- Graph matching.
- GCM loop closures.
- Nonempty SLAM merges.
- Requested keyframes and scans.
- Partner trajectory updates.

It also provides loss-tolerant trajectory export handling.

### `draco_experiments.py`

Main experiment runner.

Two experiment modes are available:

```bash
python3 draco_experiments.py byu
```

Runs the realistic distance-dependent BYU experiment across packet-loss seeds.

```bash
python3 draco_experiments.py breakpoint
```

Runs a controlled fixed-delivery-probability stress test to examine when collaborative SLAM activity degrades.

### `trajectory_analysis.py`

Performs corrected trajectory analysis.

DRACo trajectory rows are interpreted as:

```text
timestamp tx ty tz qx qy qz qw
```

Only the local/self trajectory segment is used for localization analysis. Appended partner trajectory rows are excluded from the local trajectory RMSE calculation.

Estimated and ground-truth trajectories are aligned using rigid best-fit SE(2) alignment with no scaling or reflection.

The primary trajectory metric is the arithmetic mean of the three robots' best-fit XY RMSE values. Percent change is calculated from that team-level value.

### Data

`two_robot_distance_capture.csv`

HoloOcean-derived inter-robot distance measurements used to construct experiment communication schedules.

`simulation_distance_parameters.csv`

Distance-dependent delivery parameters derived from analysis of BYU underwater acoustic modem data.

## Main Experiment Design

For the BYU-informed experiment:

1. HoloOcean distance measurements are expanded into a balanced 360-exchange schedule.
2. The same schedule is reused across packet-loss seeds.
3. A distance-dependent BYU delivery probability is calculated for every graph exchange.
4. Packet loss is applied to `Robot.receive_graph_from_neighbor`.
5. DRACo-SLAM is run under ideal and lossy communication conditions.
6. Collaboration and corrected local-trajectory metrics are compared.

The default packet-loss seeds are:

```text
38, 39, 40, 41, 42
```

## Important Scope Limitation

Communication loss is currently applied only to:

```python
Robot.receive_graph_from_neighbor
```

Local onboard sensing is not filtered.

Partner-trajectory updates and downstream requested keyframe/scan exchanges are also not independently subjected to the acoustic communication model.

The BYU-informed model represents packet availability/loss; it should not be interpreted as a fully validated latency model.

## External Dependencies

This repository builds on external research software and datasets, including:

- DRACo-SLAM2
- HoloOcean
- ROS Noetic
- BYU underwater acoustic modem data

These external projects and datasets are not redistributed in this repository.

Experiment orchestration and analysis code in this repository was developed specifically for this REU project with AI-assisted programming.

## Reproducibility

The experiment runner supports resuming completed conditions:

```bash
python3 draco_experiments.py byu --resume
```

Use:

```bash
python3 draco_experiments.py --help
python3 draco_experiments.py byu --help
python3 draco_experiments.py breakpoint --help
```

for available configuration options.

## Interpretation

Graph delivery, accepted loop closures, and graph merges measure collaborative SLAM activity.

Best-fit SE(2) XY RMSE measures local robot trajectory accuracy.

A packet-loss realization producing a lower RMSE than the ideal condition should not be interpreted as evidence that communication loss improves SLAM. Individual packet-loss realizations can vary because the identity and quality of surviving inter-robot constraints also matter.
