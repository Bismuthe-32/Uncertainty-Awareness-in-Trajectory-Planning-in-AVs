
import os
import numpy as np
import pandas as pd


def load_route(csv_path):
    df = pd.read_csv(csv_path).copy()
    df.columns = [c.strip().lower() for c in df.columns]

    required = ["x", "y", "yaw"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "speed" not in df.columns:
        velocity_cols = ["velocity_x", "velocity_y", "velocity_z"]

        if all(c in df.columns for c in velocity_cols):
            df["speed"] = np.sqrt(
                sum(df[c] ** 2 for c in velocity_cols)
            )
        else:
            df["speed"] = np.nan

    df["position_x"] = df["x"]
    df["position_y"] = df["y"]
    df["heading_deg"] = df["yaw"]

    df["has_recorded_image"] = (
        df["image"].notna()
        if "image" in df.columns
        else False
    )

    return df


def calculate_path_metrics(df):
    xy = df[["x", "y"]].to_numpy(dtype=float)

    if len(xy) < 2:
        return {
            "path_distance_m": 0.0,
            "net_displacement_m": 0.0
        }

    step_distances = np.linalg.norm(
        np.diff(xy, axis=0), axis=1
    )

    path_distance = float(step_distances.sum())

    net_displacement = float(
        np.linalg.norm(xy[-1] - xy[0])
    )

    return {
        "path_distance_m": path_distance,
        "net_displacement_m": net_displacement
    }


def validate_images(df, image_dir):
    if "image" not in df.columns:
        return {
            "found": 0,
            "missing": len(df)
        }

    found = sum(
        os.path.isfile(os.path.join(image_dir, filename))
        for filename in df["image"].dropna()
    )

    return {
        "found": found,
        "missing": len(df) - found
    }
