"""Lightweight pure-NumPy ML primitives and spatial/metric helpers for GO-MO 2024.

Designed to run identically in full Spark workstations and lightweight Python
environments without heavy binary dependencies, while remaining compatible
with Spark/scikit-learn pipelines.
"""
from __future__ import annotations

import math
import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance feature scaler with constant-column guard."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        X_clean = np.where(np.isnan(X), self.mean_, X)
        return (X_clean - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class RidgeModel:
    """Closed-form L2-regularized linear regression with built-in scaling."""

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = float(alpha)
        self.scaler = StandardScaler()
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeModel":
        Xs = self.scaler.fit_transform(X)
        y = np.asarray(y, dtype=np.float64)
        self.intercept_ = float(np.mean(y))
        yc = y - self.intercept_
        n_features = Xs.shape[1]
        gram = Xs.T @ Xs + self.alpha * np.eye(n_features, dtype=np.float64)
        self.coef_ = np.linalg.solve(gram, Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("RidgeModel must be fitted before predict.")
        Xs = self.scaler.transform(X)
        return self.intercept_ + Xs @ self.coef_


class LogisticModel:
    """L2-regularized binary logistic regression trained via gradient descent."""

    def __init__(self, lr: float = 0.15, alpha: float = 1.0, max_iter: int = 400) -> None:
        self.lr = float(lr)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.scaler = StandardScaler()
        self.coef_: np.ndarray | None = None
        self.bias_: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticModel":
        Xs = self.scaler.fit_transform(X)
        y = np.asarray(y, dtype=np.float64)
        n, d = Xs.shape
        self.coef_ = np.zeros(d, dtype=np.float64)
        self.bias_ = float(np.log(np.clip(y.mean(), 1e-4, 1 - 1e-4) / (1.0 - np.clip(y.mean(), 1e-4, 1 - 1e-4))))
        reg = self.alpha / max(n, 1)
        for _ in range(self.max_iter):
            p = self._sigmoid(Xs @ self.coef_ + self.bias_)
            err = p - y
            grad_w = (Xs.T @ err) / max(n, 1) + reg * self.coef_
            grad_b = float(np.mean(err))
            self.coef_ -= self.lr * grad_w
            self.bias_ -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("LogisticModel must be fitted before predict_proba.")
        Xs = self.scaler.transform(X)
        return self._sigmoid(Xs @ self.coef_ + self.bias_)


class KMeansModel:
    """Deterministic K-Means++ clustering with inertia and silhouette metrics."""

    def __init__(self, n_clusters: int = 5, max_iter: int = 100, random_state: int = 42) -> None:
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.scaler = StandardScaler()
        self.centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = 0.0

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.fit_transform(X)
        n = Xs.shape[0]
        k = min(self.n_clusters, max(n, 1))
        if n == 0:
            self.labels_ = np.array([], dtype=int)
            return self.labels_

        rng = np.random.default_rng(self.random_state)
        centers = [Xs[int(rng.integers(0, n))]]
        for _ in range(1, k):
            dists = np.min(np.stack([np.sum((Xs - c) ** 2, axis=1) for c in centers], axis=1), axis=1)
            probs = dists / max(float(dists.sum()), 1e-12)
            idx = int(rng.choice(n, p=probs)) if probs.sum() > 0 else int(rng.integers(0, n))
            centers.append(Xs[idx])
        centers_arr = np.stack(centers, axis=0)

        labels = np.zeros(n, dtype=int)
        for _ in range(self.max_iter):
            dist_mat = np.sum((Xs[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dist_mat, axis=1)
            new_centers = np.copy(centers_arr)
            for c_idx in range(k):
                mask = new_labels == c_idx
                if np.any(mask):
                    new_centers[c_idx] = np.mean(Xs[mask], axis=0)
            shift = np.max(np.abs(new_centers - centers_arr))
            centers_arr = new_centers
            labels = new_labels
            if shift < 1e-5:
                break

        self.centers_ = centers_arr
        self.labels_ = labels
        dist_mat = np.sum((Xs[:, None, :] - centers_arr[None, :, :]) ** 2, axis=2)
        self.inertia_ = float(np.sum(np.min(dist_mat, axis=1)))
        return labels

    def silhouette_score(self, X: np.ndarray, sample_size: int = 800) -> float:
        if self.labels_ is None or len(np.unique(self.labels_)) < 2:
            return 0.0
        Xs = self.scaler.transform(X)
        n = Xs.shape[0]
        if n > sample_size:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(n, size=sample_size, replace=False)
            Xs = Xs[idx]
            labels = self.labels_[idx]
        else:
            labels = self.labels_

        dist_mat = np.sqrt(np.maximum(0.0, np.sum((Xs[:, None, :] - Xs[None, :, :]) ** 2, axis=2)))
        scores = []
        unique_labels = np.unique(labels)
        for i in range(len(Xs)):
            own = labels[i]
            own_mask = (labels == own)
            if np.sum(own_mask) <= 1:
                continue
            a_i = float(np.sum(dist_mat[i, own_mask]) / (np.sum(own_mask) - 1))
            b_i = float("inf")
            for other in unique_labels:
                if other == own:
                    continue
                other_mask = (labels == other)
                if np.any(other_mask):
                    b_i = min(b_i, float(np.mean(dist_mat[i, other_mask])))
            denom = max(a_i, b_i, 1e-12)
            scores.append((b_i - a_i) / denom)
        return float(np.mean(scores)) if scores else 0.0


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and MAPE safely."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "mape": 0.0}
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    nz = np.abs(yt) > 1e-6
    mape = float(np.mean(np.abs(err[nz] / yt[nz])) * 100.0) if np.any(nz) else 0.0
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 4), "mape": round(mape, 2)}


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1, and ROC-AUC safely."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    mask = np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.5}
    pred = (yp >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (yt == 1)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))
    tn = int(np.sum((pred == 0) & (yt == 0)))
    acc = (tp + tn) / max(len(yt), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Exact rank-based ROC-AUC
    pos = yp[yt == 1]
    neg = yp[yt == 0]
    if len(pos) > 0 and len(neg) > 0:
        # Vectorized Mann-Whitney U
        diff = pos[:, None] - neg[None, :]
        auc = float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))
    else:
        auc = 0.5
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
    }


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray | float, lon2: np.ndarray | float) -> np.ndarray | float:
    """Great-circle distance in kilometers between point(s) on Earth."""
    r = 6371.0
    phi1 = math.radians(float(lat1))
    lam1 = math.radians(float(lon1))
    phi2 = np.radians(lat2)
    lam2 = np.radians(lon2)
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
