"""
Module: unsupervised
--------------------
Provides functions for unsupervised analyses, including:
1. Estimating optimal DBSCAN eps via k-distance elbow method with Min–Max scaling.
2. Visualizing DBSCAN clusters over any sequential column with LDA projection.
3. Estimating optimal k for KMeans via elbow and KneeLocator (Min–Max scaling).
4. Identifying and optimizing sub-seasons/clusters via KMeans with ARI-driven feature subset selection.
5. Assigning and evaluating ground-truth clusters using KMeans and ARI.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.markers as mmarkers
import matplotlib.cm as cm
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
from kneed import KneeLocator


def find_optimal_eps(data: pd.DataFrame, features: list, k: int = 5, plot: bool = True) -> float:
    """
    Finds optimal eps for DBSCAN using Min–Max scaling and k-distance knee method.
    """
    scaler = MinMaxScaler()
    X = scaler.fit_transform(data[features])
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    dists, _ = nbrs.kneighbors(X)
    k_dist = np.sort(dists[:, k-1])
    if plot:
        plt.figure(figsize=(8,5))
        plt.plot(k_dist, label=f'{k}-dist sorted')
        plt.xlabel('Points sorted by distance')
        plt.ylabel(f'Distance to {k}th neighbor')
        plt.title('k-Distance Graph')
        plt.grid(True)
        plt.legend()
        plt.show()
    knee = KneeLocator(range(len(k_dist)), k_dist, curve='convex', direction='increasing')
    eps = k_dist[knee.knee] if knee.knee is not None else np.percentile(k_dist,90)
    return float(eps)


def visualize_dbscan_clusters(
    data: pd.DataFrame,
    features: list,
    seq_col: str,
    seq_granularity: str = None,
    marker_size: int = 40,
    alpha: float = 0.7,
    min_samples: int = 5
):
    """
    Visualize DBSCAN clusters projected via LDA over any sequential column.
    """
    df = data.copy()
    if np.issubdtype(df[seq_col].dtype, np.datetime64):
        df[seq_col] = pd.to_datetime(df[seq_col])
        if seq_granularity:
            df[seq_granularity] = getattr(df[seq_col].dt, seq_granularity)
        order_col = seq_granularity or seq_col
    else:
        order_col = seq_col
    if seq_granularity and order_col != seq_col:
        df = df.groupby(order_col)[features].mean().reset_index()
    df_clean = df.dropna(subset=features+[order_col]).reset_index(drop=True)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(df_clean[features])
    eps = find_optimal_eps(df_clean, features, k=min_samples, plot=False)
    print(f'Optimal eps: {eps:.3f}, min_samples: {min_samples}')
    clusters = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    df_clean['Cluster'] = clusters
    lda = LinearDiscriminantAnalysis(n_components=1)
    df_clean['LDA_Proj'] = lda.fit_transform(X, clusters).flatten()
    coeffs = lda.coef_.flatten()
    lda_eq = ' + '.join(f'{c:.2f}*{f}' for c,f in zip(coeffs,features))
    unique_clusters = sorted(set(clusters))
    colors = cm.tab10(np.linspace(0,1,len(unique_clusters)))
    seq_vals = sorted(df_clean[order_col].unique())
    markers = list(mmarkers.MarkerStyle.markers.keys())[2:2+len(seq_vals)]
    fig, ax = plt.subplots(figsize=(6*len(unique_clusters),6))
    for idx, cl in enumerate(unique_clusters):
        sub = df_clean[df_clean['Cluster']==cl]
        for val, m in zip(seq_vals, markers):
            sel = sub[sub[order_col]==val]
            ax.scatter(sel[order_col], sel['LDA_Proj'],
                       c=[colors[idx]], marker=m, s=marker_size,
                       alpha=alpha, label=f'Cluster {cl}' if val==seq_vals[0] else '')
    ax.set_xlabel(order_col)
    ax.set_ylabel('LDA Projection')
    ax.set_title('DBSCAN Clusters LDA Projection')
    ax.legend()
    plt.tight_layout()
    plt.show()


def find_optimal_k(data: pd.DataFrame, features: list, k_range: tuple=(2,10), plot: bool=True) -> int:
    """
    Finds optimal cluster count for KMeans via elbow and KneeLocator using Min–Max scaling.
    """
    scaler = MinMaxScaler()
    X = scaler.fit_transform(data[features])
    distortions = []
    ks = list(range(k_range[0], k_range[1]+1))
    for k in ks:
        distortions.append(KMeans(n_clusters=k, random_state=42).fit(X).inertia_)
    if plot:
        plt.figure(figsize=(8,5))
        plt.plot(ks, distortions, marker='o')
        plt.xlabel('k (clusters)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method for k')
        plt.grid(True)
        plt.show()
    knee = KneeLocator(ks, distortions, curve='convex', direction='decreasing')
    return int(knee.knee or ks[0])


def identify_and_optimize_subseasons_kmeans(
    data: pd.DataFrame,
    features: list,
    seq_col: str,
    stop_iteration: bool=False
) -> dict:
    """
    Identifies optimal KMeans clusters per sequence group and optimizes feature subsets via ARI.
    """
    df = data.copy()
    if np.issubdtype(df[seq_col].dtype, np.datetime64):
        df[seq_col] = pd.to_datetime(df[seq_col])
        df['seq'] = df[seq_col].dt.year
    else:
        df['seq'] = df[seq_col]
    df['day'] = df.get('day_of_year', df.reset_index().index)
    df_clean = df.dropna(subset=features+['seq','day'])
    rand_scores = {}
    current = features.copy()
    while current:
        k_opt = find_optimal_k(df_clean, current, k_range=(2,10), plot=False)
        X = MinMaxScaler().fit_transform(df_clean[current])
        labels = KMeans(n_clusters=k_opt, random_state=42).fit_predict(X)
        df_clean['Cluster'] = labels
        seqs = sorted(df_clean['seq'].unique())
        total_ari = 0
        for i in range(len(seqs)-1):
            m1 = df_clean[df_clean['seq']==seqs[i]]
            m2 = df_clean[df_clean['seq']==seqs[i+1]]
            merged = pd.merge(m1[['day','Cluster']], m2[['day','Cluster']], on='day', suffixes=('_1','_2'))
            total_ari += adjusted_rand_score(merged['Cluster_1'], merged['Cluster_2'])
        rand_scores[tuple(current)] = total_ari/(len(seqs)-1)
        if stop_iteration or len(current)==1:
            break
        best, best_score = None, -np.inf
        for feat in current:
            subset=[f for f in current if f!=feat]
            k_sub = find_optimal_k(df_clean, subset, k_range=(2,10), plot=False)
            lab_sub = KMeans(n_clusters=k_sub, random_state=42).fit_predict(MinMaxScaler().fit_transform(df_clean[subset]))
            df_clean['Cluster'] = lab_sub
            score=0
            for i in range(len(seqs)-1):
                m1=df_clean[df_clean['seq']==seqs[i]]
                m2=df_clean[df_clean['seq']==seqs[i+1]]
                merged=pd.merge(m1[['day','Cluster']], m2[['day','Cluster']], on='day', suffixes=('_1','_2'))
                score += adjusted_rand_score(merged['Cluster_1'], merged['Cluster_2'])
            avg=score/(len(seqs)-1)
            if avg>best_score:
                best_score, best = avg, subset
        current = best
    return rand_scores


def assign_ground_truth_clusters(day_of_year: int) -> int:
    """
    Assigns ground truth cluster labels based on day_of_year.
    """
    if 74 <= day_of_year <= 168:
        return 0  # March 15 - June 17
    elif 169 <= day_of_year <= 264:
        return 1  # June 18 - September 21
    elif 265 <= day_of_year <= 359:
        return 2  # September 22 - December 25
    else:
        return 3  # December 26 - March 14


def identify_and_optimize_subseasons_kmeans_with_ground_truth(
    data: pd.DataFrame,
    features: list
) -> dict:
    """
    Identifies sub-seasons using KMeans with optimized k
    and compares clusters against ground truth assignments.
    """
    df = data.copy()
    if not np.issubdtype(df['time'].dtype, np.datetime64):
        df['time'] = pd.to_datetime(df['time'])
    df['day_of_year'] = df['time'].dt.dayofyear
    df['Ground_Truth'] = df['day_of_year'].apply(assign_ground_truth_clusters)
    df_clean = df.dropna(subset=features)
    rand_scores = {}
    current = features.copy()
    while current:
        k_opt = find_optimal_k(df_clean, current, k_range=(2,10), plot=False)
        labels = KMeans(n_clusters=k_opt, random_state=42).fit_predict(MinMaxScaler().fit_transform(df_clean[current]))
        df_clean['Cluster'] = labels
        ari = adjusted_rand_score(df_clean['Ground_Truth'], df_clean['Cluster'])
        rand_scores[tuple(current)] = ari
        if len(current)==1:
            break
        # feature elimination
        scores = {}
        for feat in current:
            subset = [f for f in current if f!=feat]
            k_s = find_optimal_k(df_clean, subset, k_range=(2,10), plot=False)
            lab_s = KMeans(n_clusters=k_s, random_state=42).fit_predict(MinMaxScaler().fit_transform(df_clean[subset]))
            ari_s = adjusted_rand_score(df_clean['Ground_Truth'], lab_s)
            scores[tuple(subset)] = ari_s
        current = list(max(scores, key=scores.get))
    return rand_scores"""
Module: unsupervised
--------------------
Provides functions for unsupervised analyses, including:
1. Estimating optimal DBSCAN eps via k-distance elbow method with Min–Max scaling.
2. Visualizing DBSCAN clusters over any sequential column with LDA projection.
3. Estimating optimal k for KMeans via elbow and KneeLocator (Min–Max scaling).
4. Identifying and optimizing sub-seasons/clusters via KMeans with ARI-driven feature subset selection.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.markers as mmarkers
import matplotlib.cm as cm
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
from kneed import KneeLocator


def find_optimal_eps(data: pd.DataFrame, features: list, k: int = 5, plot: bool = True) -> float:
    """
    Finds optimal eps for DBSCAN using Min–Max scaling and k-distance knee method.
    """
    scaler = MinMaxScaler()
    X = scaler.fit_transform(data[features])
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    dists, _ = nbrs.kneighbors(X)
    k_dist = np.sort(dists[:, k-1])
    if plot:
        plt.figure(figsize=(8,5))
        plt.plot(k_dist, label=f'{k}-dist sorted')
        plt.xlabel('Points sorted by distance')
        plt.ylabel(f'Distance to {k}th neighbor')
        plt.title('k-Distance Graph')
        plt.grid(True)
        plt.legend()
        plt.show()
    knee = KneeLocator(range(len(k_dist)), k_dist, curve='convex', direction='increasing')
    eps = k_dist[knee.knee] if knee.knee is not None else np.percentile(k_dist,90)
    return float(eps)


def visualize_dbscan_clusters(
    data: pd.DataFrame,
    features: list,
    seq_col: str,
    seq_granularity: str = None,
    marker_size: int = 40,
    alpha: float = 0.7,
    min_samples: int = 5
):
    """
    Visualize DBSCAN clusters projected via LDA over any sequential column.
    """
    df = data.copy()
    # Prepare sequential grouping
    if np.issubdtype(df[seq_col].dtype, np.datetime64):
        df[seq_col] = pd.to_datetime(df[seq_col])
        if seq_granularity:
            df[seq_granularity] = getattr(df[seq_col].dt, seq_granularity)
        order_col = seq_granularity or seq_col
    else:
        order_col = seq_col
    if seq_granularity and order_col != seq_col:
        df = df.groupby(order_col)[features].mean().reset_index()
    df_clean = df.dropna(subset=features+[order_col]).reset_index(drop=True)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(df_clean[features])
    eps = find_optimal_eps(df_clean, features, k=min_samples, plot=False)
    print(f'Optimal eps: {eps:.3f}, min_samples: {min_samples}')
    clusters = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    df_clean['Cluster'] = clusters
    lda = LinearDiscriminantAnalysis(n_components=1)
    df_clean['LDA_Proj'] = lda.fit_transform(X, clusters).flatten()
    coeffs = lda.coef_.flatten()
    lda_eq = ' + '.join(f'{c:.2f}*{f}' for c,f in zip(coeffs,features))
    unique_clusters = sorted(set(clusters))
    colors = cm.tab10(np.linspace(0,1,len(unique_clusters)))
    seq_vals = sorted(df_clean[order_col].unique())
    markers = list(mmarkers.MarkerStyle.markers.keys())[2:2+len(seq_vals)]
    fig, ax = plt.subplots(figsize=(6*len(unique_clusters),6))
    for idx, cl in enumerate(unique_clusters):
        sub = df_clean[df_clean['Cluster']==cl]
        for val, m in zip(seq_vals, markers):
            sel = sub[sub[order_col]==val]
            ax.scatter(sel[order_col], sel['LDA_Proj'],
                       c=[colors[idx]], marker=m, s=marker_size,
                       alpha=alpha, label=f'Cluster {cl}' if val==seq_vals[0] else '')
    ax.set_xlabel(order_col)
    ax.set_ylabel('LDA Projection')
    ax.set_title('DBSCAN Clusters LDA Projection')
    ax.legend()
    plt.tight_layout()
    plt.show()


def find_optimal_k(data: pd.DataFrame, features: list, k_range: tuple=(2,10), plot: bool=True) -> int:
    """
    Finds optimal cluster count for KMeans via elbow and KneeLocator using Min–Max scaling.
    """
    scaler = MinMaxScaler()
    X = scaler.fit_transform(data[features])
    distortions = []
    ks = list(range(k_range[0], k_range[1]+1))
    for k in ks:
        distortions.append(KMeans(n_clusters=k, random_state=42).fit(X).inertia_)
    if plot:
        plt.figure(figsize=(8,5))
        plt.plot(ks, distortions, marker='o')
        plt.xlabel('k (clusters)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method for k')
        plt.grid(True)
        plt.show()
    knee = KneeLocator(ks, distortions, curve='convex', direction='decreasing')
    return int(knee.knee or ks[0])


def identify_and_optimize_subseasons_kmeans(
    data: pd.DataFrame,
    features: list,
    seq_col: str,
    stop_iteration: bool=False
) -> dict:
    """
    Identifies optimal KMeans clusters per sequence group and optimizes feature subsets via ARI.
    """
    df = data.copy()
    if np.issubdtype(df[seq_col].dtype, np.datetime64):
        df[seq_col] = pd.to_datetime(df[seq_col])
        df['seq'] = df[seq_col].dt.year
    else:
        df['seq'] = df[seq_col]
    df['day'] = df.get('day_of_year', df.reset_index().index)
    df_clean = df.dropna(subset=features+['seq','day'])
    rand_scores = {}
    current = features.copy()
    while current:
        k_opt = find_optimal_k(df_clean, current, k_range=(2,10), plot=False)
        X = MinMaxScaler().fit_transform(df_clean[current])
        labels = KMeans(n_clusters=k_opt, random_state=42).fit_predict(X)
        df_clean['Cluster'] = labels
        seqs = sorted(df_clean['seq'].unique())
        total_ari = 0
        for i in range(len(seqs)-1):
            m1 = df_clean[df_clean['seq']==seqs[i]]
            m2 = df_clean[df_clean['seq']==seqs[i+1]]
            merged = pd.merge(m1[['day','Cluster']], m2[['day','Cluster']], on='day', suffixes=('_1','_2'))
            total_ari += adjusted_rand_score(merged['Cluster_1'], merged['Cluster_2'])
        rand_scores[tuple(current)] = total_ari/(len(seqs)-1)
        if stop_iteration or len(current)==1:
            break
        best = None; best_score=-np.inf
        for feat in current:
            subset=[f for f in current if f!=feat]
            k_sub = find_optimal_k(df_clean, subset, k_range=(2,10), plot=False)
            labels_sub = KMeans(n_clusters=k_sub, random_state=42).fit_predict(MinMaxScaler().fit_transform(df_clean[subset]))
            df_clean['Cluster'] = labels_sub
            score=0
            for i in range(len(seqs)-1):
                m1=df_clean[df_clean['seq']==seqs[i]]
                m2=df_clean[df_clean['seq']==seqs[i+1]]
                merged=pd.merge(m1[['day','Cluster']],m2[['day','Cluster']],on='day',suffixes=('_1','_2'))
                score+=adjusted_rand_score(merged['Cluster_1'], merged['Cluster_2'])
            avg=score/(len(seqs)-1)
            if avg>best_score:
                best_score, best = avg, subset
        current = best
    return rand_scores


def visualize_clusters_lda2d_with_elbow(
    data: pd.DataFrame,
    features: list,
    seq_col: str = 'time',
    timestamp: int = None,
    marker_size: int = 40,
    alpha: float = 0.7
):
    """
    Visualizes clusters in 2D via LDA1 vs LDA2, with an elbow plot to select optimal k.
    Uses Min–Max scaling on features.

    Parameters
    ----------
    data : pd.DataFrame
        Must contain a sequential column (`seq_col`) and features.
    features : list of str
        Columns to use for clustering.
    seq_col : str, default 'time'
        Sequential column name. If datetime, may filter by `timestamp`.
    timestamp : int, optional
        If `seq_col` is datetime, filter rows by `.dt.hour == timestamp`.
    marker_size : int, default 40
        Scatter marker size.
    alpha : float, default 0.7
        Marker transparency.
    """
    df = data.copy()
    if np.issubdtype(df[seq_col].dtype, np.datetime64):
        df[seq_col] = pd.to_datetime(df[seq_col])
        if timestamp is not None:
            df = df[df[seq_col].dt.hour == timestamp]
        else:
            df = df.groupby(df[seq_col].dt.year)[features].mean().reset_index()
    df_clean = df.dropna(subset=features).reset_index(drop=True)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(df_clean[features])
    distortions = []
    ks = list(range(2, min(11, len(df_clean))))
    for k in ks:
        distortions.append(KMeans(n_clusters=k, random_state=42).fit(X).inertia_)
    knee = KneeLocator(ks, distortions, curve='convex', direction='decreasing')
    optimal_k = knee.knee or ks[0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].plot(ks, distortions, marker='o')
    axes[0].set_title('Elbow Method')
    axes[0].set_xlabel('k'); axes[0].set_ylabel('Inertia')
    if optimal_k in ks:
        idx = ks.index(optimal_k)
        axes[0].annotate(f'k={optimal_k}', xy=(optimal_k, distortions[idx]),
                         xytext=(optimal_k+1, distortions[idx]), arrowprops=dict(arrowstyle='->', color='red'))
    labels = KMeans(n_clusters=optimal_k, random_state=42).fit_predict(X)
    lda = LinearDiscriminantAnalysis(n_components=2)
    proj = lda.fit_transform(X, labels)
    coeffs = lda.scalings_[:,:2]
    eq1 = ' + '.join(f'{c:.2f}*{f}' for c,f in zip(coeffs[:,0], features))
    eq2 = ' + '.join(f'{c:.2f}*{f}' for c,f in zip(coeffs[:,1], features))
    cmap = cm.tab10(np.linspace(0,1,optimal_k))
    for cl in range(optimal_k):
        sel = proj[labels==cl]
        axes[1].scatter(sel[:,0], sel[:,1], color=cmap[cl], s=marker_size, alpha=alpha, label=f'Cluster {cl}')
    axes[1].set_title('LDA1 vs LDA2')
    axes[1].set_xlabel(f'LDA1 = {eq1}')
    axes[1].set_ylabel(f'LDA2 = {eq2}')
    axes[1].legend()
    plt.tight_layout()
    plt.show()


def visualize_clusters_3d_plotly(
    data: pd.DataFrame,
    features: list,
    seq_col: str = 'time',
    timestamp: int = None,
    marker_size: int = 5,
    alpha: float = 0.6,
    save_as: str = None
):
    """
    Interactive 3D cluster visualization using Plotly.
    Uses original features; selects k via elbow and KneeLocator.

    Parameters
    ----------
    data : pd.DataFrame
    features : list of str (must be length>=3)
    seq_col : str
    timestamp : int, optional
    marker_size : int
    alpha : float
    save_as : str, optional
        Filename to save static image (png/svg/html).
    """
    df = data.copy()
    if np.issubdtype(df[seq_col].dtype, np.datetime64):
        df[seq_col] = pd.to_datetime(df[seq_col])
        if timestamp is not None:
            df = df[df[seq_col].dt.hour==timestamp]
        else:
            df = df.groupby(df[seq_col].dt.year)[features].mean().reset_index()
    df_clean = df.dropna(subset=features).reset_index(drop=True)
    scaler = MinMaxScaler()
    X = scaler.fit_transform(df_clean[features])
    distortions = []
    ks = list(range(2, min(11, len(df_clean))))
    for k in ks:
        distortions.append(KMeans(n_clusters=k, random_state=42).fit(X).inertia_)
    knee = KneeLocator(ks, distortions, curve='convex', direction='decreasing')
    optimal_k = knee.knee or ks[0]
    labels = KMeans(n_clusters=optimal_k, random_state=42).fit_predict(X)
    import plotly.graph_objects as go
    import plotly.express as px
    cluster_colors = px.colors.qualitative.Plotly[:optimal_k]
    fig = go.Figure()
    for cl in range(optimal_k):
        idxs = np.where(labels==cl)[0]
        d = df_clean.iloc[idxs]
        fig.add_trace(go.Scatter3d(
            x=d[features[0]], y=d[features[1]], z=d[features[2]],
            mode='markers', marker=dict(size=marker_size, color=cluster_colors[cl], opacity=alpha),
            name=f'Cluster {cl}'
        ))
    fig.update_layout(title='3D Cluster Plot', scene=dict(
        xaxis_title=features[0], yaxis_title=features[1], zaxis_title=features[2]
    ))
    fig.show()
    if save_as:
        if save_as.endswith('.html'):
            fig.write_html(save_as)
        else:
            fig.write_image(save_as)
