"""
Pairwise registration demo for ModelNet40.

This script mirrors scripts/demo.py, but it gets one pair directly from the
ModelNet40 loader and uses the ModelNet config/architecture.
"""
import argparse
import copy
import os
import sys

import numpy as np
import open3d as o3d
import torch
from easydict import EasyDict as edict
from torch.utils.data import Dataset

cwd = os.getcwd()
sys.path.append(cwd)

from configs.models import architectures
from datasets.dataloader import get_dataloader
from datasets.modelnet import get_test_datasets, get_train_datasets
from lib.benchmark_utils import get_blue, get_yellow, ransac_pose_estimation, to_o3d_pcd
from lib.utils import load_config, setup_seed
from models.architectures import KPFCNN


setup_seed(0)


class SingleModelNetPair(Dataset):
    """Wrap a ModelNet40 split so the collate function sees exactly one pair."""

    def __init__(self, dataset, index):
        super(SingleModelNetPair, self).__init__()
        self.dataset = dataset
        self.index = index
        self.config = dataset.config

    def __len__(self):
        return 1

    def __getitem__(self, item):
        return self.dataset[self.index]


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def to_tsfm(rot, trans):
    tsfm = np.eye(4, dtype=np.float64)
    tsfm[:3, :3] = to_numpy(rot)
    tsfm[:3, 3] = to_numpy(trans).reshape(3)
    return tsfm


def lighter(color, percent):
    color = np.asarray(color, dtype=np.float64)
    white = np.ones(3, dtype=np.float64)
    return color + (white - color) * percent


def score_colors(base_color, scores):
    scores = np.clip(to_numpy(scores).reshape(-1, 1), 0.0, 1.0)
    return lighter(base_color, 1.0 - scores)


def rotation_error_deg(pred_tsfm, gt_tsfm):
    r = pred_tsfm[:3, :3] @ gt_tsfm[:3, :3].T
    trace = np.trace(r)
    cos_theta = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def translation_error(pred_tsfm, gt_tsfm):
    return np.linalg.norm(pred_tsfm[:3, 3] - gt_tsfm[:3, 3])


def sample_interest_points(pcd, feats, scores, n_points, method):
    """Sample points/features for RANSAC using predicted overlap*saliency."""
    n_points_available = pcd.shape[0]
    if n_points_available <= n_points:
        return pcd, feats

    method = method.lower()
    if method == "random":
        choice = np.random.permutation(n_points_available)[:n_points]
    elif method == "topk":
        choice = torch.topk(scores.reshape(-1), n_points, dim=0)[1].detach().cpu().numpy()
    elif method == "prob":
        scores_np = np.clip(to_numpy(scores).reshape(-1), 0.0, None)
        score_sum = scores_np.sum()
        if score_sum <= 1e-12:
            choice = np.random.permutation(n_points_available)[:n_points]
        else:
            probs = scores_np / score_sum
            choice = np.random.choice(np.arange(n_points_available), size=n_points, replace=False, p=probs)
    else:
        raise ValueError("Unknown sampling method: {}".format(method))

    if isinstance(pcd, torch.Tensor):
        choice = torch.as_tensor(choice, dtype=torch.long, device=pcd.device)
    return pcd[choice], feats[choice]


def create_window(name, geometries, width, height, left, top, point_size):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=name, width=width, height=height, left=left, top=top)
    for geom in geometries:
        vis.add_geometry(geom)
    render_opt = vis.get_render_option()
    render_opt.point_size = point_size
    render_opt.background_color = np.asarray([1.0, 1.0, 1.0])
    return vis


def draw_registration_result(
    src_raw,
    tgt_raw,
    src_overlap,
    tgt_overlap,
    tsfm_pred,
    tsfm_gt=None,
    processed=None,
    show_processed=True,
    point_size=3.0,
):
    src_before = to_o3d_pcd(src_raw)
    tgt_before = to_o3d_pcd(tgt_raw)
    src_before.paint_uniform_color(get_yellow())
    tgt_before.paint_uniform_color(get_blue())

    src_overlap_pcd = copy.deepcopy(src_before)
    tgt_overlap_pcd = copy.deepcopy(tgt_before)
    src_overlap_pcd.transform(tsfm_pred)
    src_overlap_pcd.colors = o3d.utility.Vector3dVector(score_colors(get_yellow(), src_overlap))
    tgt_overlap_pcd.colors = o3d.utility.Vector3dVector(score_colors(get_blue(), tgt_overlap))

    src_pred = copy.deepcopy(src_before)
    src_pred.transform(tsfm_pred)

    windows = [
        create_window("ModelNet40 input", [src_before, tgt_before], 900, 520, 0, 0, point_size),
        create_window("Predicted overlap", [src_overlap_pcd, tgt_overlap_pcd], 900, 520, 0, 570, point_size),
        create_window(
            "Predator registration", [src_pred, copy.deepcopy(tgt_before)], 900, 520, 920, 0, point_size
        ),
    ]

    if tsfm_gt is not None:
        src_gt = copy.deepcopy(src_before)
        src_gt.transform(tsfm_gt)
        windows.append(
            create_window(
                "Ground truth registration",
                [src_gt, copy.deepcopy(tgt_before)],
                900,
                520,
                920,
                570,
                point_size,
            )
        )

    if processed is not None and show_processed:
        if processed.get("cleaned") is not None:
            windows.append(
                create_window(
                    "Cleaned registered point cloud",
                    [copy.deepcopy(processed["cleaned"])],
                    900,
                    520,
                    1840,
                    0,
                    point_size,
                )
            )
        if processed.get("mesh") is not None:
            mesh_vis = copy.deepcopy(processed["mesh"])
            mesh_vis.compute_vertex_normals()
            mesh_vis.paint_uniform_color([0.72, 0.72, 0.68])
            windows.append(
                create_window(
                    "Fitted surface mesh",
                    [mesh_vis],
                    900,
                    520,
                    1840,
                    570,
                    point_size,
                )
            )

    while True:
        keep_running = True
        for vis in windows:
            keep_running = vis.poll_events() and keep_running
            vis.update_renderer()
        if not keep_running:
            break

    for vis in windows:
        vis.destroy_window()


def point_count(pcd):
    return len(pcd.points) if pcd is not None else 0


def mesh_count(mesh):
    if mesh is None:
        return 0, 0
    return len(mesh.vertices), len(mesh.triangles)


def select_finite_points(pcd):
    points = np.asarray(pcd.points)
    if points.size == 0:
        return pcd
    finite = np.isfinite(points).all(axis=1)
    if finite.all():
        return pcd
    return pcd.select_by_index(np.where(finite)[0])


def paint_if_empty(pcd, color):
    if not pcd.has_colors():
        pcd.paint_uniform_color(color)
    return pcd


def smooth_point_cloud(pcd, iterations, knn, smooth_lambda):
    if iterations <= 0 or knn <= 1 or point_count(pcd) <= knn:
        return pcd

    smoothed = copy.deepcopy(pcd)
    colors = np.asarray(smoothed.colors).copy() if smoothed.has_colors() else None
    smooth_lambda = float(np.clip(smooth_lambda, 0.0, 1.0))

    for _ in range(iterations):
        points = np.asarray(smoothed.points)
        tree = o3d.geometry.KDTreeFlann(smoothed)
        new_points = points.copy()
        for idx, point in enumerate(points):
            count, nn_indices, _ = tree.search_knn_vector_3d(point, knn + 1)
            if count > 1:
                neighbor_points = points[np.asarray(nn_indices[1:count], dtype=np.int64)]
                new_points[idx] = (1.0 - smooth_lambda) * point + smooth_lambda * neighbor_points.mean(axis=0)
        smoothed.points = o3d.utility.Vector3dVector(new_points)

    if colors is not None and colors.shape[0] == point_count(smoothed):
        smoothed.colors = o3d.utility.Vector3dVector(colors)
    return smoothed


def estimate_normals(pcd, args):
    if point_count(pcd) == 0:
        return pcd

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=args.normal_radius, max_nn=args.normal_max_nn)
    )
    if args.orient_normals_k > 0 and point_count(pcd) > args.orient_normals_k:
        try:
            pcd.orient_normals_consistent_tangent_plane(args.orient_normals_k)
        except RuntimeError as exc:
            print("Normal orientation skipped: {}".format(exc))
    return pcd


def cleanup_mesh(mesh, args):
    if mesh is None:
        return None

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    if args.mesh_smooth_method != "none" and args.mesh_smooth_iterations > 0 and len(mesh.triangles) > 0:
        if args.mesh_smooth_method == "taubin":
            mesh = mesh.filter_smooth_taubin(number_of_iterations=args.mesh_smooth_iterations)
        elif args.mesh_smooth_method == "laplacian":
            mesh = mesh.filter_smooth_laplacian(number_of_iterations=args.mesh_smooth_iterations)
        elif args.mesh_smooth_method == "simple":
            mesh = mesh.filter_smooth_simple(number_of_iterations=args.mesh_smooth_iterations)

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def fit_surface_mesh(pcd, args):
    if args.mesh_method == "none" or point_count(pcd) < 4:
        return None

    try:
        if args.mesh_method == "poisson":
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=args.poisson_depth
            )
            densities = np.asarray(densities)
            if args.poisson_density_quantile > 0 and densities.size == len(mesh.vertices):
                vertices_to_remove = densities < np.quantile(densities, args.poisson_density_quantile)
                mesh.remove_vertices_by_mask(vertices_to_remove)
            if args.crop_mesh_to_bbox:
                mesh = mesh.crop(pcd.get_axis_aligned_bounding_box())
        elif args.mesh_method == "ball_pivoting":
            distances = np.asarray(pcd.compute_nearest_neighbor_distance())
            avg_distance = float(np.mean(distances)) if distances.size > 0 else args.post_voxel_size
            radii = args.ball_radii or [avg_distance * 1.5, avg_distance * 3.0]
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pcd, o3d.utility.DoubleVector(radii)
            )
        elif args.mesh_method == "alpha":
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, args.alpha)
        else:
            raise ValueError("Unknown mesh method: {}".format(args.mesh_method))
    except RuntimeError as exc:
        print("Mesh reconstruction failed: {}".format(exc))
        return None

    return cleanup_mesh(mesh, args)


def postprocess_registration(src_raw, tgt_raw, tsfm_pred, args):
    src_registered = to_o3d_pcd(src_raw)
    src_registered.transform(tsfm_pred)
    src_registered.paint_uniform_color(get_yellow())

    tgt = to_o3d_pcd(tgt_raw)
    tgt.paint_uniform_color(get_blue())

    merged = src_registered + tgt
    merged = select_finite_points(merged)
    merged = paint_if_empty(merged, [0.65, 0.65, 0.65])

    cleaned = copy.deepcopy(merged)
    if args.post_voxel_size > 0:
        cleaned = cleaned.voxel_down_sample(args.post_voxel_size)

    if args.stat_nb_neighbors > 0 and args.stat_std_ratio > 0 and point_count(cleaned) > args.stat_nb_neighbors:
        cleaned, _ = cleaned.remove_statistical_outlier(
            nb_neighbors=args.stat_nb_neighbors,
            std_ratio=args.stat_std_ratio,
        )

    if (
        args.radius_outlier_radius > 0
        and args.radius_outlier_min_neighbors > 0
        and point_count(cleaned) > args.radius_outlier_min_neighbors
    ):
        cleaned, _ = cleaned.remove_radius_outlier(
            nb_points=args.radius_outlier_min_neighbors,
            radius=args.radius_outlier_radius,
        )

    cleaned = smooth_point_cloud(
        cleaned,
        iterations=args.pcd_smooth_iterations,
        knn=args.pcd_smooth_knn,
        smooth_lambda=args.pcd_smooth_lambda,
    )
    cleaned = estimate_normals(cleaned, args)
    mesh = fit_surface_mesh(cleaned, args)

    return {
        "source_registered": src_registered,
        "target": tgt,
        "merged": merged,
        "cleaned": cleaned,
        "mesh": mesh,
    }


def save_outputs(output_dir, src_raw, tgt_raw, tsfm_pred, tsfm_gt, processed=None, save_obj=False):
    os.makedirs(output_dir, exist_ok=True)

    src_pred = to_o3d_pcd(src_raw)
    src_pred.transform(tsfm_pred)
    tgt = to_o3d_pcd(tgt_raw)

    o3d.io.write_point_cloud(os.path.join(output_dir, "source_registered_pred.ply"), src_pred)
    o3d.io.write_point_cloud(os.path.join(output_dir, "target.ply"), tgt)
    np.savetxt(os.path.join(output_dir, "transform_pred.txt"), tsfm_pred)
    np.savetxt(os.path.join(output_dir, "transform_gt.txt"), tsfm_gt)

    if processed is not None:
        if processed.get("merged") is not None:
            o3d.io.write_point_cloud(os.path.join(output_dir, "registered_merged_raw.ply"), processed["merged"])
        if processed.get("cleaned") is not None:
            o3d.io.write_point_cloud(os.path.join(output_dir, "registered_cleaned_smoothed.ply"), processed["cleaned"])
        if processed.get("mesh") is not None:
            o3d.io.write_triangle_mesh(os.path.join(output_dir, "registered_mesh.ply"), processed["mesh"])
            if save_obj:
                o3d.io.write_triangle_mesh(os.path.join(output_dir, "registered_mesh.obj"), processed["mesh"])


def move_inputs_to_device(inputs, device):
    for key, value in inputs.items():
        if isinstance(value, list):
            inputs[key] = [item.to(device) for item in value]
        elif isinstance(value, dict):
            inputs[key] = value
        else:
            inputs[key] = value.to(device)
    return inputs


def build_model(config):
    config.architecture = architectures[config.dataset]
    model = KPFCNN(config).to(config.device)
    return model


def load_pretrained(model, pretrain_path, device):
    state = torch.load(pretrain_path, map_location=device)
    state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state

    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)


def build_dataset(config, split):
    if split == "test":
        return get_test_datasets(config)

    train_set, val_set = get_train_datasets(config)
    if split == "train":
        return train_set
    if split == "val":
        return val_set
    raise ValueError("Unknown split: {}".format(split))


def get_category_name(dataset, inputs):
    sample = inputs.get("sample", {})
    label = sample.get("label", None)
    if label is None:
        return "unknown"
    label = int(np.asarray(label).reshape(-1)[0])
    if hasattr(dataset, "to_category"):
        return dataset.to_category(label)
    return str(label)


def run_demo(config, dataset, demo_loader, args):
    config.model.eval()
    inputs = next(iter(demo_loader))
    inputs = move_inputs_to_device(inputs, config.device)

    with torch.no_grad():
        feats, scores_overlap, scores_saliency = config.model(inputs)

    len_src = int(inputs["stack_lengths"][0][0].detach().cpu().item())
    pcd = inputs["points"][0].detach().cpu()
    feats = feats.detach().cpu()
    scores_overlap = scores_overlap.detach().cpu()
    scores_saliency = scores_saliency.detach().cpu()

    src_pcd, tgt_pcd = pcd[:len_src], pcd[len_src:]
    src_feats, tgt_feats = feats[:len_src], feats[len_src:]
    src_overlap, tgt_overlap = scores_overlap[:len_src], scores_overlap[len_src:]
    src_saliency, tgt_saliency = scores_saliency[:len_src], scores_saliency[len_src:]

    src_scores = src_overlap * src_saliency
    tgt_scores = tgt_overlap * tgt_saliency
    src_pcd_ransac, src_feats_ransac = sample_interest_points(
        src_pcd, src_feats, src_scores, args.n_points, args.sampling
    )
    tgt_pcd_ransac, tgt_feats_ransac = sample_interest_points(
        tgt_pcd, tgt_feats, tgt_scores, args.n_points, args.sampling
    )

    tsfm_pred = ransac_pose_estimation(
        src_pcd_ransac,
        tgt_pcd_ransac,
        src_feats_ransac,
        tgt_feats_ransac,
        mutual=args.mutual,
        distance_threshold=args.distance_threshold,
        ransac_n=args.ransac_n,
    )
    tsfm_gt = to_tsfm(inputs["rot"], inputs["trans"])

    category = get_category_name(dataset, inputs)
    print("ModelNet40 sample index: {}".format(args.index))
    print("Category: {}".format(category))
    print("Source/target points: {} / {}".format(src_pcd.shape[0], tgt_pcd.shape[0]))
    print("RANSAC sampled points: {} / {}".format(src_pcd_ransac.shape[0], tgt_pcd_ransac.shape[0]))
    print("Rotation error (deg): {:.4f}".format(rotation_error_deg(tsfm_pred, tsfm_gt)))
    print("Translation error: {:.6f}".format(translation_error(tsfm_pred, tsfm_gt)))
    print("Predicted transform:\n{}".format(tsfm_pred))
    print("Ground truth transform:\n{}".format(tsfm_gt))

    src_raw = inputs["src_pcd_raw"].detach().cpu()
    tgt_raw = inputs["tgt_pcd_raw"].detach().cpu()

    processed = None
    if not args.no_postprocess:
        processed = postprocess_registration(src_raw, tgt_raw, tsfm_pred, args)
        mesh_vertices, mesh_triangles = mesh_count(processed.get("mesh"))
        print("Merged registered points: {}".format(point_count(processed.get("merged"))))
        print("Cleaned/smoothed points: {}".format(point_count(processed.get("cleaned"))))
        print("Mesh vertices/triangles: {} / {}".format(mesh_vertices, mesh_triangles))

    if args.output_dir:
        save_outputs(
            args.output_dir,
            src_raw,
            tgt_raw,
            tsfm_pred,
            tsfm_gt,
            processed=processed,
            save_obj=args.save_obj,
        )
        print("Saved point clouds and transforms to {}".format(args.output_dir))

    if not args.no_vis:
        draw_registration_result(
            src_raw,
            tgt_raw,
            src_overlap,
            tgt_overlap,
            tsfm_pred,
            None if args.no_gt_window else tsfm_gt,
            processed=processed,
            show_processed=not args.no_processed_window,
            point_size=args.point_size,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Predator registration on one ModelNet40 pair.")
    parser.add_argument(
        "config",
        nargs="?",
        default="configs/test/modelnet.yaml",
        type=str,
        help="Path to the ModelNet config file.",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split to sample.")
    parser.add_argument("--index", default=0, type=int, help="Index of the ModelNet40 sample to visualize.")
    parser.add_argument("--pretrain", default=None, type=str, help="Override pretrained weight path.")
    parser.add_argument("--n_points", default=600, type=int, help="Number of points sampled for RANSAC.")
    parser.add_argument(
        "--sampling",
        default="prob",
        choices=["prob", "topk", "random"],
        help="Interest point sampling strategy.",
    )
    parser.add_argument("--distance_threshold", default=0.025, type=float, help="RANSAC correspondence threshold.")
    parser.add_argument("--ransac_n", default=3, type=int, help="Number of points used by each RANSAC hypothesis.")
    parser.add_argument("--mutual", action="store_true", help="Use mutual feature matches before RANSAC.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    parser.add_argument("--num_workers", default=0, type=int, help="DataLoader workers for the demo pair.")
    parser.add_argument(
        "--neighborhood_limits",
        nargs="+",
        type=int,
        default=None,
        help="Optional precomputed KPConv neighborhood limits, e.g. --neighborhood_limits 38 36 35.",
    )
    parser.add_argument("--no_vis", action="store_true", help="Run registration without opening Open3D windows.")
    parser.add_argument("--no_gt_window", action="store_true", help="Do not open the ground-truth registration window.")
    parser.add_argument(
        "--no_processed_window",
        action="store_true",
        help="Do not open post-processed point cloud and mesh windows.",
    )
    parser.add_argument("--point_size", default=3.0, type=float, help="Open3D render point size.")
    parser.add_argument("--output_dir", default=None, type=str, help="Optional folder to save predicted PLY outputs.")
    parser.add_argument("--save_obj", action="store_true", help="Also save the reconstructed mesh as OBJ.")

    parser.add_argument("--no_postprocess", action="store_true", help="Disable registered point cloud post-processing.")
    parser.add_argument("--post_voxel_size", default=0.003, type=float, help="Voxel size for merged cloud cleanup.")
    parser.add_argument(
        "--stat_nb_neighbors",
        default=20,
        type=int,
        help="Neighbors used by statistical outlier removal. Set 0 to disable.",
    )
    parser.add_argument(
        "--stat_std_ratio",
        default=2.0,
        type=float,
        help="Standard deviation ratio for statistical outlier removal.",
    )
    parser.add_argument(
        "--radius_outlier_radius",
        default=0.0,
        type=float,
        help="Radius for radius outlier removal. Default 0 disables it.",
    )
    parser.add_argument(
        "--radius_outlier_min_neighbors",
        default=8,
        type=int,
        help="Minimum neighbors for radius outlier removal.",
    )
    parser.add_argument("--pcd_smooth_iterations", default=0, type=int, help="Point cloud Laplacian smoothing passes.")
    parser.add_argument("--pcd_smooth_knn", default=12, type=int, help="KNN count for point cloud smoothing.")
    parser.add_argument("--pcd_smooth_lambda", default=0.1, type=float, help="Point cloud smoothing strength.")
    parser.add_argument("--normal_radius", default=0.08, type=float, help="Normal estimation search radius.")
    parser.add_argument("--normal_max_nn", default=30, type=int, help="Max neighbors for normal estimation.")
    parser.add_argument(
        "--orient_normals_k",
        default=12,
        type=int,
        help="K for consistent normal orientation. Set 0 to disable.",
    )
    parser.add_argument(
        "--mesh_method",
        default="poisson",
        choices=["poisson", "ball_pivoting", "alpha", "none"],
        help="Surface fitting / mesh reconstruction method.",
    )
    parser.add_argument("--poisson_depth", default=10, type=int, help="Poisson reconstruction depth.")
    parser.add_argument(
        "--poisson_density_quantile",
        default=0.002,
        type=float,
        help="Remove low-density Poisson vertices below this quantile.",
    )
    parser.add_argument("--crop_mesh_to_bbox", action="store_true", help="Crop reconstructed mesh to the cloud bbox.")
    parser.add_argument(
        "--ball_radii",
        nargs="+",
        type=float,
        default=None,
        help="Ball-pivoting radii. If omitted, radii are inferred from nearest-neighbor distance.",
    )
    parser.add_argument("--alpha", default=0.04, type=float, help="Alpha value for alpha-shape reconstruction.")
    parser.add_argument("--mesh_smooth_iterations", default=5, type=int, help="Mesh smoothing iterations.")
    parser.add_argument(
        "--mesh_smooth_method",
        default="taubin",
        choices=["taubin", "laplacian", "simple", "none"],
        help="Mesh smoothing filter.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = edict(load_config(args.config))
    config.batch_size = 1
    config.num_workers = args.num_workers

    use_cuda = (not args.cpu) and config.gpu_mode and torch.cuda.is_available()
    config.device = torch.device("cuda" if use_cuda else "cpu")

    dataset = build_dataset(config, args.split)
    if args.index < 0 or args.index >= len(dataset):
        raise ValueError("Index {} is outside split '{}' with {} samples.".format(args.index, args.split, len(dataset)))

    config.model = build_model(config)
    pretrain_path = args.pretrain or config.pretrain
    if not os.path.exists(pretrain_path):
        fallback = os.path.join("weights", "modelnet.pth")
        if os.path.exists(fallback):
            pretrain_path = fallback
        else:
            raise FileNotFoundError("Cannot find pretrained weights: {}".format(pretrain_path))
    load_pretrained(config.model, pretrain_path, config.device)
    print("Loaded pretrained weights: {}".format(pretrain_path))
    print("Running on device: {}".format(config.device))

    if args.neighborhood_limits is None:
        _, neighborhood_limits = get_dataloader(
            dataset=dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
        )
    else:
        neighborhood_limits = args.neighborhood_limits
        if len(neighborhood_limits) != config.num_layers:
            raise ValueError(
                "Expected {} neighborhood limits, got {}.".format(config.num_layers, len(neighborhood_limits))
            )

    demo_set = SingleModelNetPair(dataset, args.index)
    demo_loader, _ = get_dataloader(
        dataset=demo_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        neighborhood_limits=neighborhood_limits,
    )

    run_demo(config, dataset, demo_loader, args)
