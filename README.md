# drone-vla-nav

Language-guided navigation for a ground robot, seen from a drone. The model gets an aerial image with the robot drawn on it and an operator instruction such as *"Reach the car in the top left corner, avoid the grass"*, and returns 8 waypoints. It proposes several candidate trajectories and a selector keeps the best one according to progress, safety and feasibility.

Everything runs on free Kaggle GPUs (T4, fp16).

## Pipeline

```mermaid
flowchart LR
    A[aerial crop + robot marker] --> V[Qwen2-VL-2B + LoRA]
    I[instruction] --> V
    V -->|target box + 8 waypoints, K samples| C[candidates]
    A --> S[SegFormer-B0] --> M[traversability map]
    M --> P[A* to the predicted box]
    V --> P --> C
    I -->|constraint| P
    C --> SEL[selector: box distance, consensus, cost, collisions, constraint, turns]
    M --> SEL
    SEL --> T[trajectory]
```

## Data

[Semantic Drone Dataset](https://www.tugraz.at/index.php?id=22387) (400 images, 24 classes). Images are split 320 / 40 / 40 **before** any sample is generated.

- Classes are mapped to a traversal cost: paved area and gravel are free, grass, dirt and low vegetation are costly, rocks very costly, everything else (water, roofs, walls, fences, trees, cars, people…) is blocked.
- Each sample is a square crop resized to 512 px, read on a 100×100 grid. Thin obstacles such as fences get a lower blocking threshold so they do not vanish on the grid.
- The goal is a landmark (car, tree, building, pool, person, bike) referred to by its position, by distance to the robot, by size, or by its name when it is unique. The robot has to reach the point of that object closest to it.
- An optional constraint (*avoid the grass*, *stay on paved paths*) changes the cost map. In most constrained samples the unconstrained shortest path would break the constraint.
- The reference trajectory is A* on the modified cost map, reduced to 8 waypoints chosen so that every straight segment stays collision-free.
- Instructions come from several template families. A separate set of phrasings is kept for testing only.

About 17.5k training samples, 1k validation, 1k test. Generated images are not in the repo (the dataset licence forbids redistributing modified versions).

## What did not work, and why it matters

| Model | Output | Success @5 cells |
|---|---|---|
| SmolVLM-256M, LoRA | 8 waypoints as text | 4.7 % |
| Qwen2-VL-2B, LoRA (4k samples) | 8 waypoints in [0, 1000) | 3.3 % |
| Qwen2-VL-2B, LoRA (6k samples) | target box, then 8 waypoints | 7.3 % (box correct 87 %) |

The models learned the output format and the overall shape of a path, but not where to go. A zero-shot probe (notebook 02c) showed that Qwen2-VL already localises the referred object in 76 % of cases with its native grounding format. Asking for the box first lifts that to 87 % after fine-tuning, while the written waypoints still stop off target. So the language model is used for what it does well, grounding the instruction, and the geometry is left to a planner on the predicted map.

An earlier version of the data also had a bug: among the many cells tied at the same distance from the landmark, the goal was the first one in raster order, an arbitrary corner of the object. No model can learn that. The goal is now the approach point closest to the robot.

## Results

400 test cases from the 40 held-out images. *Reached*: last waypoint within 5 cells of the goal. *Safe*: reached, no collision and no constraint violation, checked on the ground-truth map. Violations are counted on constrained instructions only.

| Method | Reached | Safe | Collision | Violation | Final error (cells) |
|---|---|---|---|---|---|
| Straight line, true goal given | 100 % | 50.5 % | 39.0 % | 46.8 % | 0 |
| A* on the SegFormer map, no language, true goal given | 100 % | 63.8 % | 20.2 % | 53.8 % | 0 |
| VLM waypoints | 6.2 % | 2.8 % | 52.5 % | 47.5 % | 22.0 |
| **VLM box + A\*** | **63.5 %** | **42.2 %** | 31.8 % | **13.9 %** | 11.3 |
| Best of 5 answers + selector | 61.0 % | 40.2 % | 32.2 % | 15.2 % | 11.6 |
| **VLM box + A\*, safer map** | 60.2 % | **48.5 %** | **16.8 %** | **12.7 %** | 12.2 |

- Grounding the instruction with the VLM and planning on the predicted map is ten times better than letting the model write the waypoints.
- The instruction matters for the constraint: 13.9 % violations against 53.8 % for A* that knows the goal but not the instruction.
- With the original map most failures were collisions, and they came from the map itself: A* with the true goal also collides in 20 % of cases on it (val mIoU 0.58, cost group correct on 94 % of grid cells).
- The safer map (notebook 03b) marks a pixel as an obstacle when SegFormer gives the obstacle classes at least 20 % probability, and cells next to an obstacle get an extra cost in A*. The margin is not blocked, so goals right next to an object stay reachable. Settings were picked on validation. On test, collisions drop from 31.8 % to 16.8 % and safe success goes from 42.2 % to 48.5 %, for 3 points of reached goals. With the same map, A* given the true goal reaches 64.8 % safe success, so the gap left to close is mostly in picking the right target.
- A first version blocked the margin instead. It gave the same safe success on test with fewer collisions (13.0 %) but lost more goals (58.5 % reached), because the approach point ended up inside the inflated area. Most remaining collisions happen in the last step, where the predicted edge of the object is off by a cell or two.
- The selector does not beat the first answer on test. Its weights, tuned on validation, reach 37 % safe success there against 25.5 % with uniform weights and 39.5 % for an oracle pick, but the sampled answers mostly agree on the same box, so there is little to choose from.

Robustness of VLM box + A*:

| Condition | Reached | Safe |
|---|---|---|
| Instructions seen in training | 63.5 % | 42.2 % |
| Reworded instructions, never seen | 59.0 % | 40.8 % |
| Darker image (×0.6) | 63.8 % | 43.0 % |
| Lower contrast (×0.5) | 61.8 % | 36.5 % |
| Gaussian blur (σ = 2 px) | 29.0 % | 14.5 % |

Rewording and lighting changes cost little. Blur breaks both the grounding and the segmentation.

Candidate trajectories in grey, selected one in orange, A* reference dashed in white, consensus box in cyan:

![best of K](figures/best_of_k.png)

Failure cases, from left to right: wrong target, collision, constraint violated, stopped short.

![failures](figures/failures.png)

## Limitations

- Synthetic task on real images: instructions come from templates and references from A*, not from human demonstrations.
- Flat 2D world on a 100×100 grid, no robot dynamics, no height, no moving obstacles.
- Single image, open loop. The robot position is given, as it would come from localisation.
- No simulation and no sim-to-real.

## With more time

- Go further on the map: a larger SegFormer, training crops that include the robot marker, and an approach point chosen outside the inflated area so safety does not cost reached goals.
- Train the VLM on the full set and evaluate the whole test split. More diverse candidates (different boxes, not only different samples) would give the selector something to work with.
- Replace the text action head with a diffusion or flow-matching head on top of the VLM features, as in π0 or SmolVLA, and train with LeRobot.
- Close the loop in ROS2 / Gazebo: a node that takes the drone image and the instruction and publishes a `nav_msgs/Path`, re-planning as the robot moves.

## Repo

```
src/
  terrain.py        classes, cost map, collisions and constraint checks
  astar.py          A* and path length
  instructions.py   instruction templates (train and held-out)
  generate.py       sample generation
  segmentation.py   SegFormer training and prediction helpers
  vlm.py            SmolVLM formatting (notebook 02)
  qwen_vlm.py       Qwen2-VL formatting, grounded answers, generation
  selector.py       candidate planning, features, selector, evaluation
  metrics.py, viz.py
notebooks/
  01_data_generation.ipynb
  01b_segformer.ipynb
  02_vlm_finetuning.ipynb        SmolVLM-256M
  02b_qwen2vl_finetuning.ipynb   Qwen2-VL-2B
  02c_grounding_probe.ipynb
  03_selection_evaluation.ipynb
  03b_safer_map.ipynb
```

The notebooks run on Kaggle in this order. Each one takes the outputs of the previous ones as inputs and clones this repository for the code.
