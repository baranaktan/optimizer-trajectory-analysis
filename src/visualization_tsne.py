import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import pickle
import os


def load_trajectories(optimizer_name):
    """Load saved weight trajectories"""
    with open(f'result/{optimizer_name}_trajectories.pkl', 'rb') as f:
        trajectories = pickle.load(f)
    return trajectories


def visualize_trajectories_tsne(trajectories, optimizer_name, save_dir='result', perplexity=30):
    """
    Visualize weight trajectories using t-SNE
    
    trajectories: list of 5 trajectories, each is a list of w vectors (epochs, 2d+1)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Prepare data for t-SNE
    # Combine all trajectories into one array, keeping track of which trajectory each point belongs to
    all_weights = []
    trajectory_labels = []
    epoch_labels = []
    
    for traj_idx, trajectory in enumerate(trajectories):
        for epoch_idx, w in enumerate(trajectory):
            all_weights.append(w)
            trajectory_labels.append(traj_idx)
            epoch_labels.append(epoch_idx)
    
    all_weights = np.array(all_weights)
    trajectory_labels = np.array(trajectory_labels)
    epoch_labels = np.array(epoch_labels)
    
    print(f"Fitting t-SNE for {optimizer_name}...")
    print(f"Total points: {len(all_weights)}, Dimension: {all_weights.shape[1]}")
    
    # Apply t-SNE
    # Use a reasonable perplexity based on number of points
    n_samples = len(all_weights)
    actual_perplexity = min(perplexity, n_samples - 1)
    
    tsne = TSNE(n_components=2, perplexity=actual_perplexity, 
                random_state=42, max_iter=1000, verbose=1)
    weights_2d = tsne.fit_transform(all_weights)
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Colors for 5 different trajectories
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    color_names = ['Mavi', 'Kırmızı', 'Yeşil', 'Turuncu', 'Mor']
    
    # Plot each trajectory
    for traj_idx in range(5):
        # Get points for this trajectory
        mask = trajectory_labels == traj_idx
        traj_points = weights_2d[mask]
        traj_epochs = epoch_labels[mask]
        
        # Sort by epoch to draw trajectory
        sort_idx = np.argsort(traj_epochs)
        traj_points = traj_points[sort_idx]
        traj_epochs = traj_epochs[sort_idx]
        
        # Plot trajectory line
        ax.plot(traj_points[:, 0], traj_points[:, 1], 
               color=colors[traj_idx], alpha=0.6, linewidth=2,
               label=f'Yörünge {traj_idx + 1} ({color_names[traj_idx]})')
        
        # Mark start point
        ax.scatter(traj_points[0, 0], traj_points[0, 1], 
                  color=colors[traj_idx], s=100, marker='o', 
                  edgecolors='black', linewidths=2, zorder=5,
                  label=f'Başlangıç {traj_idx + 1}')
        
        # Mark end point
        ax.scatter(traj_points[-1, 0], traj_points[-1, 1], 
                  color=colors[traj_idx], s=100, marker='s', 
                  edgecolors='black', linewidths=2, zorder=5,
                  label=f'Bitiş {traj_idx + 1}')
        
        # Add arrows to show direction (every 50 epochs)
        for i in range(0, len(traj_points) - 1, max(1, len(traj_points) // 20)):
            dx = traj_points[i+1, 0] - traj_points[i, 0]
            dy = traj_points[i+1, 1] - traj_points[i, 1]
            if np.sqrt(dx**2 + dy**2) > 0.1:  # Only draw if movement is significant
                ax.arrow(traj_points[i, 0], traj_points[i, 1], 
                        dx * 0.8, dy * 0.8,
                        head_width=0.3, head_length=0.3, 
                        fc=colors[traj_idx], ec=colors[traj_idx], 
                        alpha=0.4, length_includes_head=True)
    
    ax.set_xlabel('t-SNE Boyut 1', fontsize=12)
    ax.set_ylabel('t-SNE Boyut 2', fontsize=12)
    ax.set_title(f'{optimizer_name.upper()} Optimizasyonu: Ağırlık Yörüngeleri (t-SNE 2D Görselleştirme)', 
                 fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{optimizer_name}_tsne_trajectories.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved t-SNE visualization to {save_dir}/{optimizer_name}_tsne_trajectories.png")
    
    # Print interpretation
    print(f"\n{'='*60}")
    print(f"{optimizer_name.upper()} Optimizasyonu - Yörünge Analizi:")
    print(f"{'='*60}")
    
    # Calculate some statistics
    for traj_idx in range(5):
        mask = trajectory_labels == traj_idx
        traj_points = weights_2d[mask]
        traj_epochs = epoch_labels[mask]
        sort_idx = np.argsort(traj_epochs)
        traj_points = traj_points[sort_idx]
        
        # Calculate total distance traveled
        distances = np.sqrt(np.sum(np.diff(traj_points, axis=0)**2, axis=1))
        total_distance = np.sum(distances)
        avg_distance_per_epoch = np.mean(distances)
        
        # Calculate final distance from start
        final_distance = np.sqrt(np.sum((traj_points[-1] - traj_points[0])**2))
        
        print(f"\nYörünge {traj_idx + 1}:")
        print(f"  Toplam yol: {total_distance:.2f}")
        print(f"  Epoch başına ortalama hareket: {avg_distance_per_epoch:.4f}")
        print(f"  Başlangıçtan bitişe mesafe: {final_distance:.2f}")
        print(f"  Toplam epoch sayısı: {len(traj_points)}")


def main():
    """Main function to create t-SNE visualizations"""
    optimizers = ['gd', 'sgd', 'adam']
    
    print("t-SNE Görselleştirme Başlatılıyor...")
    print("="*60)
    
    for optimizer in optimizers:
        print(f"\n{optimizer.upper()} için t-SNE görselleştirme oluşturuluyor...")
        
        try:
            # Load trajectories
            trajectories = load_trajectories(optimizer)
            
            # Create visualization
            visualize_trajectories_tsne(trajectories, optimizer)
            
        except FileNotFoundError:
            print(f"Uyarı: {optimizer}_trajectories.pkl bulunamadı. "
                  f"Önce modeltraining.py çalıştırılmalı.")
        except Exception as e:
            print(f"Hata: {optimizer} için görselleştirme oluşturulurken hata: {e}")
    
    print("\n" + "="*60)
    print("t-SNE görselleştirmeleri tamamlandı!")
    print("="*60)
    
    # Print general interpretation
    print("\n" + "="*60)
    print("GENEL YORUM:")
    print("="*60)
    print("""
1. Yörüngelerin Yakınsama Davranışı:
   - Farklı başlangıç noktalarından başlayan yörüngeler, optimizasyon sürecinde
     farklı yollar izleyebilir veya benzer bölgelere yakınsayabilir.
   
2. Optimizasyon Algoritması Karşılaştırması:
   - GD (Gradient Descent): Genellikle daha düzgün ve öngörülebilir yörüngeler
   - SGD (Stochastic Gradient Descent): Daha fazla gürültü ve değişkenlik
   - Adam: Genellikle daha hızlı yakınsama ve adaptif öğrenme oranı
   
3. Yörünge Özellikleri:
   - Başlangıç noktaları (daire): İlk ağırlık değerleri
   - Bitiş noktaları (kare): Son ağırlık değerleri
   - Ok işaretleri: Optimizasyon yönünü gösterir
   
4. Yakınsama Analizi:
   - Yörüngeler birbirine yakınsa, farklı başlangıçlardan benzer çözümlere ulaşılıyor demektir
   - Yörüngeler uzaksa, farklı lokal minimumlara yakınsanıyor olabilir
    """)


if __name__ == '__main__':
    main()

