#!/usr/bin/env python3
"""
Simple Graph Cut CNN Demo
========================

A working demonstration of graph cut regularized CNN without ABC optimization.
This version focuses on showing the integration working properly.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from torch.utils.data import TensorDataset, DataLoader
import time
import os

# Create simplified Graph Cut CNN without complex ABC integration
class SimpleGraphCutCNN(nn.Module):
    """
    Simplified Graph Cut Regularized CNN for demonstration.
    """
    
    def __init__(self, input_channels=3, num_classes=5, feature_dim=32):
        super().__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        
        # Feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, num_classes)
        )
    
    def forward(self, x):
        # Extract features
        feat_maps = self.features(x)
        features = feat_maps.view(feat_maps.size(0), -1)
        
        # Classify
        logits = self.classifier(features)
        
        return logits, features
    
    def compute_graph_cut_loss(self, features, labels, k=5):
        """
        Compute normalized cut loss for graph regularization.
        """
        batch_size = features.size(0)
        
        if batch_size < k:
            return torch.tensor(0.0, device=features.device)
        
        # Compute pairwise distances
        dist_matrix = torch.cdist(features, features, p=2)
        
        # Create k-nearest neighbor graph
        # Get k smallest distances (excluding self)
        _, indices = torch.topk(dist_matrix, k+1, largest=False, dim=1)
        indices = indices[:, 1:]  # Remove self-connections
        
        # Create adjacency matrix
        adj_matrix = torch.zeros(batch_size, batch_size, device=features.device)
        for i in range(batch_size):
            adj_matrix[i, indices[i]] = 1.0
        
        # Make symmetric
        adj_matrix = (adj_matrix + adj_matrix.t()) / 2
        
        # Compute degree matrix
        degree = adj_matrix.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree + 1e-6, -0.5)
        
        # Compute normalized Laplacian
        D_inv_sqrt = torch.diag(degree_inv_sqrt)
        L_norm = torch.eye(batch_size, device=features.device) - D_inv_sqrt @ adj_matrix @ D_inv_sqrt
        
        # Compute graph cut loss
        # Encourage features from same class to be close in the graph
        cut_loss = 0.0
        for class_id in torch.unique(labels):
            class_mask = (labels == class_id).float()
            if class_mask.sum() > 1:
                cut_value = torch.trace(class_mask.unsqueeze(0) @ L_norm @ class_mask.unsqueeze(1))
                cut_loss += cut_value
        
        return cut_loss / batch_size


class SimpleTrainer:
    """Simplified trainer for graph cut CNN"""
    
    def __init__(self, model, device='cpu', learning_rate=0.001, graph_cut_weight=0.1):
        self.model = model.to(device)
        self.device = device
        self.graph_cut_weight = graph_cut_weight
        
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
        self.history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'graph_cut_loss': []
        }
    
    def train_epoch(self, train_loader, epoch):
        self.model.train()
        total_loss = 0.0
        total_graph_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            logits, features = self.model(data)
            
            # Classification loss
            class_loss = self.criterion(logits, target)
            
            # Graph cut loss
            graph_cut_loss = self.model.compute_graph_cut_loss(features, target)
            
            # Total loss
            total_loss_batch = class_loss + self.graph_cut_weight * graph_cut_loss
            
            # Backward pass
            total_loss_batch.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += total_loss_batch.item()
            total_graph_loss += graph_cut_loss.item()
            
            pred = logits.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
            if batch_idx == 0:  # Print first batch stats
                accuracy = 100. * correct / total
                print(f"Epoch {epoch+1}, Batch {batch_idx}: Loss={total_loss_batch.item():.4f}, "
                      f"Acc={accuracy:.2f}%, Graph Cut={graph_cut_loss.item():.4f}")
        
        # Record epoch statistics
        avg_loss = total_loss / len(train_loader)
        avg_accuracy = 100. * correct / total
        avg_graph_loss = total_graph_loss / len(train_loader)
        
        self.history['loss'].append(avg_loss)
        self.history['accuracy'].append(avg_accuracy)
        self.history['graph_cut_loss'].append(avg_graph_loss)
        
        return avg_loss, avg_accuracy
    
    def evaluate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                logits, features = self.model(data)
                loss = self.criterion(logits, target)
                
                total_loss += loss.item()
                pred = logits.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
                all_features.append(features.cpu().numpy())
                all_labels.append(target.cpu().numpy())
        
        accuracy = 100. * correct / total
        avg_loss = total_loss / len(val_loader)
        
        # Compute clustering metrics
        features_np = np.vstack(all_features)
        labels_np = np.hstack(all_labels)
        
        # Use features for clustering
        from sklearn.cluster import KMeans
        n_clusters = len(np.unique(labels_np))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features_np)
        
        nmi = normalized_mutual_info_score(labels_np, cluster_labels)
        ari = adjusted_rand_score(labels_np, cluster_labels)
        
        self.history['val_loss'].append(avg_loss)
        self.history['val_accuracy'].append(accuracy)
        
        return {
            'test_accuracy': accuracy,
            'test_loss': avg_loss,
            'nmi': nmi,
            'ari': ari
        }
    
    def train(self, train_loader, val_loader, num_epochs=10):
        print(f"🚀 Starting simple CNN training with graph cut regularization")
        print(f"   Device: {self.device}")
        print(f"   Graph cut weight: {self.graph_cut_weight}")
        
        for epoch in range(num_epochs):
            print(f"\n📊 Epoch {epoch+1}/{num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # Validate every few epochs
            if (epoch + 1) % 3 == 0 or epoch == num_epochs - 1:
                val_metrics = self.evaluate(val_loader)
                print(f"   Validation - Loss: {val_metrics['test_loss']:.4f}, "
                      f"Accuracy: {val_metrics['test_accuracy']:.2f}%, "
                      f"NMI: {val_metrics['nmi']:.4f}")
        
        print("✅ Training completed!")
        return self.history


def create_demo_dataset(num_samples=400, image_size=32):
    """Create a simple demo dataset"""
    images = []
    labels = []
    
    for i in range(num_samples):
        # Create simple synthetic images with patterns
        image = np.zeros((3, image_size, image_size))
        
        # 5 different pattern types
        pattern_type = i % 5
        
        if pattern_type == 0:  # Red squares
            image[0, 10:22, 10:22] = 0.8
            image[1, 10:22, 10:22] = 0.2
            image[2, 10:22, 10:22] = 0.2
        elif pattern_type == 1:  # Green circles
            center = image_size // 2
            y, x = np.ogrid[:image_size, :image_size]
            mask = (x - center)**2 + (y - center)**2 < 64
            image[0, mask] = 0.2
            image[1, mask] = 0.8
            image[2, mask] = 0.2
        elif pattern_type == 2:  # Blue stripes
            for j in range(0, image_size, 4):
                image[0, j:j+2, :] = 0.2
                image[1, j:j+2, :] = 0.2
                image[2, j:j+2, :] = 0.8
        elif pattern_type == 3:  # Yellow diagonal
            for j in range(image_size):
                if j < image_size - 2:
                    image[0, j, j:j+3] = 0.8
                    image[1, j, j:j+3] = 0.8
                    image[2, j, j:j+3] = 0.2
        else:  # Purple checkerboard
            for y in range(0, image_size, 8):
                for x in range(0, image_size, 8):
                    if (y//8 + x//8) % 2 == 0:
                        image[0, y:y+8, x:x+8] = 0.6
                        image[1, y:y+8, x:x+8] = 0.2
                        image[2, y:y+8, x:x+8] = 0.8
        
        # Add noise
        image += 0.1 * np.random.random((3, image_size, image_size))
        image = np.clip(image, 0, 1)
        
        images.append(image)
        labels.append(pattern_type)
    
    return torch.FloatTensor(images), torch.LongTensor(labels)


def compare_models():
    """Compare standard CNN vs Graph Cut CNN"""
    print("🔬 Comparing Standard CNN vs Graph Cut CNN")
    print("=" * 45)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dataset
    print("📊 Creating demo dataset...")
    images, labels = create_demo_dataset(num_samples=300, image_size=32)
    
    # Split dataset
    train_size = int(0.8 * len(images))
    train_images, train_labels = images[:train_size], labels[:train_size]
    test_images, test_labels = images[train_size:], labels[train_size:]
    
    # Create data loaders
    train_dataset = TensorDataset(train_images, train_labels)
    test_dataset = TensorDataset(test_images, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    results = {}
    
    # Test configurations
    configs = [
        {"name": "Standard CNN", "graph_cut_weight": 0.0},
        {"name": "Graph Cut CNN (Low)", "graph_cut_weight": 0.05},
        {"name": "Graph Cut CNN (High)", "graph_cut_weight": 0.2}
    ]
    
    for config in configs:
        print(f"\n🧠 Training {config['name']}...")
        
        # Create model
        model = SimpleGraphCutCNN(input_channels=3, num_classes=5, feature_dim=32)
        
        # Create trainer
        trainer = SimpleTrainer(
            model=model,
            device=device,
            learning_rate=0.002,
            graph_cut_weight=config["graph_cut_weight"]
        )
        
        # Train
        start_time = time.time()
        history = trainer.train(
            train_loader=train_loader,
            val_loader=test_loader,
            num_epochs=8
        )
        training_time = time.time() - start_time
        
        # Final evaluation
        final_metrics = trainer.evaluate(test_loader)
        
        results[config["name"]] = {
            "accuracy": final_metrics["test_accuracy"],
            "nmi": final_metrics["nmi"],
            "ari": final_metrics["ari"],
            "training_time": training_time,
            "history": history
        }
        
        print(f"   ✅ Final Accuracy: {final_metrics['test_accuracy']:.2f}%")
        print(f"   📊 NMI: {final_metrics['nmi']:.4f}")
        print(f"   📊 ARI: {final_metrics['ari']:.4f}")
        print(f"   ⏱️  Time: {training_time:.1f}s")
    
    # Visualize results
    visualize_comparison(results)
    
    return results


def visualize_comparison(results):
    """Visualize comparison results"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    models = list(results.keys())
    
    # Plot 1: Final accuracies
    accuracies = [results[model]["accuracy"] for model in models]
    bars = axes[0, 0].bar(models, accuracies, color=['lightblue', 'orange', 'lightgreen'])
    axes[0, 0].set_title('Final Test Accuracy')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    for bar, acc in zip(bars, accuracies):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{acc:.1f}%', ha='center', va='bottom')
    
    # Plot 2: Clustering quality (NMI)
    nmis = [results[model]["nmi"] for model in models]
    bars = axes[0, 1].bar(models, nmis, color=['lightcoral', 'gold', 'lightpink'])
    axes[0, 1].set_title('Clustering Quality (NMI)')
    axes[0, 1].set_ylabel('NMI Score')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    for bar, nmi in zip(bars, nmis):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{nmi:.3f}', ha='center', va='bottom')
    
    # Plot 3: Training time
    times = [results[model]["training_time"] for model in models]
    bars = axes[0, 2].bar(models, times, color=['wheat', 'lightsteelblue', 'plum'])
    axes[0, 2].set_title('Training Time')
    axes[0, 2].set_ylabel('Time (seconds)')
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # Plot 4: Training curves (loss)
    for i, model in enumerate(models):
        history = results[model]["history"]
        epochs = range(1, len(history['loss']) + 1)
        axes[1, 0].plot(epochs, history['loss'], marker='o', label=model)
    axes[1, 0].set_title('Training Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Training curves (accuracy)
    for i, model in enumerate(models):
        history = results[model]["history"]
        epochs = range(1, len(history['accuracy']) + 1)
        axes[1, 1].plot(epochs, history['accuracy'], marker='s', label=model)
    axes[1, 1].set_title('Training Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Graph cut loss
    for i, model in enumerate(models):
        history = results[model]["history"]
        if len(history['graph_cut_loss']) > 0:
            epochs = range(1, len(history['graph_cut_loss']) + 1)
            axes[1, 2].plot(epochs, history['graph_cut_loss'], marker='^', label=model)
    axes[1, 2].set_title('Graph Cut Loss')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Graph Cut Loss')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('simple_graph_cut_cnn_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("📊 Comparison saved as 'simple_graph_cut_cnn_comparison.png'")


def demo_feature_visualization():
    """Demonstrate feature visualization"""
    print("\n🎨 Feature Visualization Demo")
    print("=" * 30)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create small dataset
    images, labels = create_demo_dataset(num_samples=50, image_size=24)
    
    # Create and train model
    model = SimpleGraphCutCNN(input_channels=3, num_classes=5, feature_dim=16)
    trainer = SimpleTrainer(model, device=device, graph_cut_weight=0.1)
    
    # Quick training
    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=10, shuffle=True)
    
    print("🚀 Quick training for feature demo...")
    trainer.train(loader, loader, num_epochs=5)
    
    # Extract features for visualization
    model.eval()
    with torch.no_grad():
        sample_images = images[:20].to(device)
        sample_labels = labels[:20]
        logits, features = model(sample_images)
        predictions = logits.argmax(dim=1)
    
    # Visualize
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    
    for i in range(20):
        row, col = i // 5, i % 5
        
        # Show original image
        img = sample_images[i].cpu().permute(1, 2, 0).numpy()
        axes[row, col].imshow(img)
        axes[row, col].set_title(f'True:{sample_labels[i].item()}, '
                                f'Pred:{predictions[i].item()}')
        axes[row, col].axis('off')
    
    plt.suptitle('Sample Images with Predictions')
    plt.tight_layout()
    plt.savefig('feature_demo.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("🎨 Feature demo saved as 'feature_demo.png'")


def main():
    """Main demonstration"""
    print("🧠 Simple Graph Cut CNN Integration Demo")
    print("=" * 40)
    print("This demo shows graph cut regularization in CNN training.\n")
    
    # Check environment
    print(f"✅ PyTorch: {torch.__version__}")
    print(f"✅ Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    try:
        # Run main comparison
        results = compare_models()
        
        # Feature visualization
        demo_feature_visualization()
        
        # Summary
        print(f"\n🎉 Demo completed successfully!")
        print(f"\n💡 Key findings:")
        
        best_model = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_nmi_model = max(results.keys(), key=lambda k: results[k]['nmi'])
        
        print(f"   🏆 Best accuracy: {best_model} ({results[best_model]['accuracy']:.1f}%)")
        print(f"   📊 Best clustering: {best_nmi_model} (NMI: {results[best_nmi_model]['nmi']:.3f})")
        
        if 'Graph Cut' in best_nmi_model:
            print(f"   ✨ Graph cut regularization improved clustering quality!")
        
        print(f"\n📁 Generated files:")
        print(f"   📈 simple_graph_cut_cnn_comparison.png")
        print(f"   🎨 feature_demo.png")
        
    except Exception as e:
        print(f"❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()