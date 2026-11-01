"""
Graph-Cut Regularized CNN with ABC Optimization
===============================================

This module implements a CNN architecture that incorporates graph cut regularization
to encourage features that naturally produce low normalized cut values between clusters.
The ABC algorithm optimizes both CNN hyperparameters and the balance between 
standard CNN loss and graph cut regularization.

Key Features:
- Graph cut regularization for CNN features
- ABC-optimized CNN hyperparameters
- Normalized cut loss computation
- Feature-based graph construction
- Segmentation and clustering applications
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import time
import os
from typing import Dict, List, Tuple, Optional, Any

# Import ABC framework components
try:
    from ..core.enhanced_abc import EnhancedABC
    from ..core.base_abc import BaseABC
    ABC_AVAILABLE = True
except ImportError:
    print("⚠️  ABC framework not available - using simplified implementation")
    ABC_AVAILABLE = False


class GraphCutRegularizedCNN(nn.Module):
    """
    CNN with graph cut regularization for improved clustering/segmentation.
    
    The network learns features that minimize both classification/reconstruction loss
    and normalized cut values when features are used to construct similarity graphs.
    """
    
    def __init__(self, 
                 input_channels: int = 3,
                 num_classes: int = 10,
                 feature_dim: int = 128,
                 conv_channels: List[int] = [32, 64, 128],
                 use_batch_norm: bool = True,
                 dropout_rate: float = 0.2,
                 graph_k: int = 10):
        """
        Initialize the graph cut regularized CNN.
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output classes
            feature_dim: Dimension of feature representation
            conv_channels: List of convolutional layer channels
            use_batch_norm: Whether to use batch normalization
            dropout_rate: Dropout rate
            graph_k: Number of neighbors for k-NN graph construction
        """
        super(GraphCutRegularizedCNN, self).__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.graph_k = graph_k
        
        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        in_channels = input_channels
        
        for out_channels in conv_channels:
            layers = [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            ]
            
            if use_batch_norm:
                layers.insert(1, nn.BatchNorm2d(out_channels))
            
            self.conv_layers.append(nn.Sequential(*layers))
            self.conv_layers.append(nn.MaxPool2d(2, 2))
            in_channels = out_channels
        
        # Feature extraction layers
        self.feature_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(conv_channels[-1] * 16, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        
        # Classification head
        self.classifier = nn.Linear(feature_dim, num_classes)
        
        # Graph cut computation
        self.register_buffer('similarity_threshold', torch.tensor(0.5))
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both logits and features.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Tuple of (logits, features)
        """
        # Convolutional layers
        for layer in self.conv_layers:
            x = layer(x)
        
        # Feature extraction
        features = self.feature_extractor(x)
        
        # Classification
        logits = self.classifier(features)
        
        return logits, features
    
    def compute_graph_cut_loss(self, 
                              features: torch.Tensor, 
                              labels: Optional[torch.Tensor] = None,
                              num_clusters: Optional[int] = None) -> torch.Tensor:
        """
        Compute normalized cut loss for the feature representations.
        
        Args:
            features: Feature tensor of shape (batch_size, feature_dim)
            labels: Ground truth labels (optional)
            num_clusters: Number of clusters for k-means (if labels not provided)
            
        Returns:
            Normalized cut loss tensor
        """
        batch_size = features.size(0)
        
        if batch_size < 2:
            return torch.tensor(0.0, device=features.device, requires_grad=True)
        
        # Normalize features
        features_norm = F.normalize(features, p=2, dim=1)
        
        # Compute pairwise similarities
        similarity_matrix = torch.mm(features_norm, features_norm.t())
        
        # Create adjacency matrix (threshold similarities)
        adjacency = (similarity_matrix > self.similarity_threshold).float()
        
        # Compute degree matrix
        degrees = torch.sum(adjacency, dim=1)
        degree_matrix = torch.diag(degrees)
        
        # Compute Laplacian matrix
        laplacian = degree_matrix - adjacency
        
        # Get cluster assignments
        if labels is not None:
            cluster_assignments = labels
        else:
            # Use k-means clustering on features
            if num_clusters is None:
                num_clusters = min(10, batch_size // 2)
            
            with torch.no_grad():
                features_np = features_norm.detach().cpu().numpy()
                kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
                cluster_assignments = torch.tensor(
                    kmeans.fit_predict(features_np), 
                    device=features.device
                )
        
        # Compute normalized cut
        unique_clusters = torch.unique(cluster_assignments)
        total_cut = 0.0
        
        for cluster_id in unique_clusters:
            cluster_mask = (cluster_assignments == cluster_id)
            cluster_indices = torch.where(cluster_mask)[0]
            
            if len(cluster_indices) < 2:
                continue
            
            # Cut value: edges from cluster to outside
            cluster_adj = adjacency[cluster_indices]
            cut_value = torch.sum(cluster_adj) - torch.sum(cluster_adj[:, cluster_indices])
            
            # Volume: total degree of cluster nodes
            volume = torch.sum(degrees[cluster_indices])
            
            if volume > 0:
                total_cut += cut_value / volume
        
        return total_cut
    
    def get_feature_similarity_graph(self, features: torch.Tensor) -> nx.Graph:
        """
        Create NetworkX graph from feature similarities.
        
        Args:
            features: Feature tensor
            
        Returns:
            NetworkX graph
        """
        features_np = features.detach().cpu().numpy()
        
        # Create k-NN graph
        adjacency = kneighbors_graph(
            features_np, 
            n_neighbors=min(self.graph_k, len(features_np)-1),
            mode='connectivity',
            include_self=False
        )
        
        # Convert to NetworkX graph
        G = nx.from_scipy_sparse_array(adjacency)
        
        # Add feature-based edge weights
        for edge in G.edges():
            i, j = edge
            similarity = np.dot(features_np[i], features_np[j]) / (
                np.linalg.norm(features_np[i]) * np.linalg.norm(features_np[j])
            )
            G.edges[edge]['weight'] = max(0, similarity)
        
        return G


class GraphCutCNNTrainer:
    """
    Trainer for graph cut regularized CNN with ABC optimization.
    """
    
    def __init__(self, 
                 model: GraphCutRegularizedCNN,
                 device: torch.device = None,
                 learning_rate: float = 0.001,
                 graph_cut_weight: float = 0.1,
                 abc_optimize: bool = True):
        """
        Initialize the trainer.
        
        Args:
            model: The CNN model to train
            device: Computing device
            learning_rate: Learning rate for optimizer
            graph_cut_weight: Weight for graph cut regularization
            abc_optimize: Whether to use ABC for hyperparameter optimization
        """
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.learning_rate = learning_rate
        self.graph_cut_weight = graph_cut_weight
        self.abc_optimize = abc_optimize and ABC_AVAILABLE
        
        # Initialize optimizer and loss function
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.train_history = {
            'loss': [],
            'classification_loss': [],
            'graph_cut_loss': [],
            'accuracy': [],
            'normalized_cut_values': []
        }
        
    def train_epoch(self, 
                   train_loader: DataLoader,
                   epoch: int,
                   verbose: bool = True) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            verbose: Whether to print progress
            
        Returns:
            Dictionary of metrics for this epoch
        """
        self.model.train()
        
        total_loss = 0.0
        total_classification_loss = 0.0
        total_graph_cut_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            logits, features = self.model(data)
            
            # Classification loss
            classification_loss = self.criterion(logits, targets)
            
            # Graph cut regularization loss
            graph_cut_loss = self.model.compute_graph_cut_loss(features, targets)
            
            # Combined loss
            total_loss_batch = classification_loss + self.graph_cut_weight * graph_cut_loss
            
            # Backward pass
            total_loss_batch.backward()
            self.optimizer.step()
            
            # Update statistics
            total_loss += total_loss_batch.item()
            total_classification_loss += classification_loss.item()
            total_graph_cut_loss += graph_cut_loss.item()
            
            predicted = logits.argmax(dim=1)
            total_correct += (predicted == targets).sum().item()
            total_samples += targets.size(0)
            
            if verbose and batch_idx % 100 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}: '
                      f'Loss={total_loss_batch.item():.4f}, '
                      f'Acc={100.*total_correct/total_samples:.2f}%')
        
        # Calculate epoch metrics
        epoch_metrics = {
            'loss': total_loss / len(train_loader),
            'classification_loss': total_classification_loss / len(train_loader),
            'graph_cut_loss': total_graph_cut_loss / len(train_loader),
            'accuracy': 100.0 * total_correct / total_samples
        }
        
        return epoch_metrics
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for data, targets in test_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                logits, features = self.model(data)
                
                loss = self.criterion(logits, targets)
                total_loss += loss.item()
                
                predicted = logits.argmax(dim=1)
                total_correct += (predicted == targets).sum().item()
                total_samples += targets.size(0)
                
                all_features.append(features.cpu())
                all_labels.append(targets.cpu())
        
        # Compute clustering metrics on features
        all_features = torch.cat(all_features, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        
        # K-means clustering on learned features
        num_clusters = len(np.unique(all_labels))
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        cluster_pred = kmeans.fit_predict(all_features)
        
        # Clustering metrics
        nmi = normalized_mutual_info_score(all_labels, cluster_pred)
        ari = adjusted_rand_score(all_labels, cluster_pred)
        
        metrics = {
            'test_loss': total_loss / len(test_loader),
            'test_accuracy': 100.0 * total_correct / total_samples,
            'nmi': nmi,
            'ari': ari
        }
        
        return metrics
    
    def abc_optimize_hyperparameters(self, 
                                   train_loader: DataLoader,
                                   val_loader: DataLoader,
                                   num_epochs: int = 5) -> Dict[str, Any]:
        """
        Use ABC algorithm to optimize hyperparameters.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs for each hyperparameter evaluation
            
        Returns:
            Best hyperparameters found by ABC
        """
        if not self.abc_optimize:
            print("ABC optimization not available")
            return {}
        
        print("🐝 Starting ABC hyperparameter optimization...")
        
        def objective_function(params):
            """Objective function for ABC optimization"""
            try:
                # Extract hyperparameters
                lr = params[0]
                graph_cut_weight = params[1]
                dropout_rate = params[2]
                
                # Create new model with these parameters
                temp_model = GraphCutRegularizedCNN(
                    input_channels=self.model.input_channels,
                    num_classes=self.model.num_classes,
                    feature_dim=self.model.feature_dim,
                    dropout_rate=dropout_rate
                ).to(self.device)
                
                # Create temporary trainer
                temp_trainer = GraphCutCNNTrainer(
                    temp_model,
                    device=self.device,
                    learning_rate=lr,
                    graph_cut_weight=graph_cut_weight,
                    abc_optimize=False
                )
                
                # Train for a few epochs
                for epoch in range(num_epochs):
                    temp_trainer.train_epoch(train_loader, epoch, verbose=False)
                
                # Evaluate
                metrics = temp_trainer.evaluate(val_loader)
                
                # Objective: maximize validation accuracy + clustering quality
                objective_value = metrics['test_accuracy'] + 10 * metrics['nmi']
                
                return objective_value
                
            except Exception as e:
                print(f"Error in objective function: {e}")
                return -1000  # Return very bad score for invalid parameters
        
        # Define parameter bounds
        bounds = [
            (0.0001, 0.01),    # Learning rate
            (0.01, 1.0),       # Graph cut weight
            (0.1, 0.5)         # Dropout rate
        ]
        
        # Run ABC optimization
        if ABC_AVAILABLE:
            abc = EnhancedABC(
                num_bees=15,
                bounds=bounds,
                objective_function=objective_function,
                max_iterations=20,
                is_minimize=False  # Maximize the objective
            )
            
            best_params, best_score = abc.optimize()
            
            best_hyperparams = {
                'learning_rate': best_params[0],
                'graph_cut_weight': best_params[1],
                'dropout_rate': best_params[2],
                'best_score': best_score
            }
            
            print(f"🎯 Best hyperparameters found:")
            print(f"   Learning rate: {best_hyperparams['learning_rate']:.6f}")
            print(f"   Graph cut weight: {best_hyperparams['graph_cut_weight']:.4f}")
            print(f"   Dropout rate: {best_hyperparams['dropout_rate']:.3f}")
            print(f"   Best score: {best_hyperparams['best_score']:.4f}")
            
            return best_hyperparams
        else:
            print("ABC optimization not available")
            return {}
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: DataLoader,
              num_epochs: int = 10,
              optimize_hyperparams: bool = False) -> Dict[str, List]:
        """
        Full training pipeline.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            optimize_hyperparams: Whether to optimize hyperparameters with ABC
            
        Returns:
            Training history
        """
        print(f"🚀 Starting CNN training with graph cut regularization")
        print(f"   Device: {self.device}")
        print(f"   Initial learning rate: {self.learning_rate}")
        print(f"   Graph cut weight: {self.graph_cut_weight}")
        
        # Optimize hyperparameters if requested
        if optimize_hyperparams:
            best_hyperparams = self.abc_optimize_hyperparameters(
                train_loader, val_loader, num_epochs=3
            )
            
            if best_hyperparams:
                # Update trainer with best hyperparameters
                self.learning_rate = best_hyperparams['learning_rate']
                self.graph_cut_weight = best_hyperparams['graph_cut_weight']
                
                # Recreate optimizer with new learning rate
                self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
                
                print(f"✅ Updated hyperparameters from ABC optimization")
        
        # Training loop
        for epoch in range(num_epochs):
            print(f"\n📊 Epoch {epoch+1}/{num_epochs}")
            
            # Train epoch
            epoch_metrics = self.train_epoch(train_loader, epoch+1)
            
            # Update history
            for key, value in epoch_metrics.items():
                self.train_history[key].append(value)
            
            # Evaluate on validation set
            if epoch % 5 == 0 or epoch == num_epochs - 1:
                val_metrics = self.evaluate(val_loader)
                print(f"   Validation - Loss: {val_metrics['test_loss']:.4f}, "
                      f"Accuracy: {val_metrics['test_accuracy']:.2f}%, "
                      f"NMI: {val_metrics['nmi']:.4f}")
        
        print(f"\n✅ Training completed!")
        return self.train_history


def create_synthetic_dataset(num_samples: int = 1000, 
                           image_size: int = 32,
                           num_classes: int = 5,
                           noise_level: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create synthetic dataset for testing graph cut CNN.
    
    Args:
        num_samples: Number of samples to generate
        image_size: Size of square images
        num_classes: Number of classes
        noise_level: Amount of noise to add
        
    Returns:
        Tuple of (images, labels)
    """
    images = []
    labels = []
    
    for _ in range(num_samples):
        # Random class
        class_id = np.random.randint(0, num_classes)
        
        # Create pattern based on class
        image = np.zeros((3, image_size, image_size))
        
        if class_id == 0:  # Horizontal stripes
            for i in range(0, image_size, 4):
                image[:, i:i+2, :] = 1.0
        elif class_id == 1:  # Vertical stripes
            for i in range(0, image_size, 4):
                image[:, :, i:i+2] = 1.0
        elif class_id == 2:  # Checkerboard
            for i in range(0, image_size, 8):
                for j in range(0, image_size, 8):
                    if (i//8 + j//8) % 2 == 0:
                        image[:, i:i+8, j:j+8] = 1.0
        elif class_id == 3:  # Circle
            center = image_size // 2
            radius = image_size // 3
            y, x = np.ogrid[:image_size, :image_size]
            mask = (x - center)**2 + (y - center)**2 <= radius**2
            image[:, mask] = 1.0
        else:  # Random pattern
            image = np.random.random((3, image_size, image_size))
        
        # Add noise
        image += noise_level * np.random.random((3, image_size, image_size))
        image = np.clip(image, 0, 1)
        
        images.append(image)
        labels.append(class_id)
    
    return torch.FloatTensor(images), torch.LongTensor(labels)


def visualize_training_results(trainer: GraphCutCNNTrainer, 
                             save_path: str = "cnn_graph_cut_results.png"):
    """
    Visualize training results and graph cut effects.
    
    Args:
        trainer: Trained CNN trainer
        save_path: Path to save visualization
    """
    history = trainer.train_history
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Training loss
    axes[0, 0].plot(history['loss'], 'b-', label='Total Loss', linewidth=2)
    axes[0, 0].plot(history['classification_loss'], 'r--', label='Classification Loss')
    axes[0, 0].plot(history['graph_cut_loss'], 'g:', label='Graph Cut Loss')
    axes[0, 0].set_title('Training Loss Components')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Training accuracy
    axes[0, 1].plot(history['accuracy'], 'b-', linewidth=2)
    axes[0, 1].set_title('Training Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].grid(True)
    
    # Loss ratio
    if len(history['classification_loss']) > 0 and len(history['graph_cut_loss']) > 0:
        loss_ratio = [gc/(cl+1e-8) for cl, gc in zip(history['classification_loss'], history['graph_cut_loss'])]
        axes[0, 2].plot(loss_ratio, 'purple', linewidth=2)
        axes[0, 2].set_title('Graph Cut / Classification Loss Ratio')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Ratio')
        axes[0, 2].grid(True)
    
    # Model architecture visualization
    axes[1, 0].text(0.1, 0.5, 
                   f"Model Architecture:\n"
                   f"• Input: {trainer.model.input_channels} channels\n"
                   f"• Features: {trainer.model.feature_dim}D\n"
                   f"• Classes: {trainer.model.num_classes}\n"
                   f"• Graph k-NN: {trainer.model.graph_k}\n"
                   f"• Graph cut weight: {trainer.graph_cut_weight:.3f}",
                   transform=axes[1, 0].transAxes,
                   fontsize=12,
                   verticalalignment='center',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    axes[1, 0].set_title('Model Configuration')
    axes[1, 0].axis('off')
    
    # Training statistics
    if history['loss']:
        final_loss = history['loss'][-1]
        final_acc = history['accuracy'][-1]
        max_acc = max(history['accuracy'])
        
        axes[1, 1].text(0.1, 0.5,
                       f"Training Statistics:\n"
                       f"• Final Loss: {final_loss:.4f}\n"
                       f"• Final Accuracy: {final_acc:.2f}%\n"
                       f"• Max Accuracy: {max_acc:.2f}%\n"
                       f"• Total Epochs: {len(history['loss'])}\n"
                       f"• Device: {trainer.device}",
                       transform=axes[1, 1].transAxes,
                       fontsize=12,
                       verticalalignment='center',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))
    axes[1, 1].set_title('Training Summary')
    axes[1, 1].axis('off')
    
    # Graph cut effectiveness
    axes[1, 2].text(0.1, 0.5,
                   f"Graph Cut Integration:\n"
                   f"• Regularizes feature learning\n"
                   f"• Encourages cluster-aware features\n"
                   f"• Improves segmentation quality\n"
                   f"• ABC optimizes balance\n"
                   f"• Real-time cut computation",
                   transform=axes[1, 2].transAxes,
                   fontsize=12,
                   verticalalignment='center',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))
    axes[1, 2].set_title('Benefits')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"📊 Training visualization saved as '{save_path}'")


def main():
    """
    Demonstration of graph cut regularized CNN with ABC optimization.
    """
    print("🧠 Graph Cut Regularized CNN with ABC Optimization")
    print("=" * 55)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create synthetic dataset
    print("\n📊 Creating synthetic dataset...")
    images, labels = create_synthetic_dataset(num_samples=1000, num_classes=5)
    
    # Split dataset
    train_size = int(0.7 * len(images))
    val_size = int(0.15 * len(images))
    
    train_images = images[:train_size]
    train_labels = labels[:train_size]
    val_images = images[train_size:train_size+val_size]
    val_labels = labels[train_size:train_size+val_size]
    test_images = images[train_size+val_size:]
    test_labels = labels[train_size+val_size:]
    
    # Create data loaders
    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)
    test_dataset = TensorDataset(test_images, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    print(f"   Test samples: {len(test_dataset)}")
    
    # Create model
    print("\n🏗️  Creating graph cut regularized CNN...")
    model = GraphCutRegularizedCNN(
        input_channels=3,
        num_classes=5,
        feature_dim=64,
        conv_channels=[16, 32, 64],
        dropout_rate=0.2,
        graph_k=8
    )
    
    # Create trainer
    trainer = GraphCutCNNTrainer(
        model=model,
        device=device,
        learning_rate=0.001,
        graph_cut_weight=0.1,
        abc_optimize=ABC_AVAILABLE
    )
    
    # Train model
    print("\n🚀 Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=15,
        optimize_hyperparams=True  # Use ABC to optimize hyperparameters
    )
    
    # Final evaluation
    print("\n📊 Final evaluation...")
    test_metrics = trainer.evaluate(test_loader)
    
    print(f"   Test Accuracy: {test_metrics['test_accuracy']:.2f}%")
    print(f"   Test Loss: {test_metrics['test_loss']:.4f}")
    print(f"   Normalized Mutual Information: {test_metrics['nmi']:.4f}")
    print(f"   Adjusted Rand Index: {test_metrics['ari']:.4f}")
    
    # Visualize results
    print("\n🎨 Creating visualizations...")
    visualize_training_results(trainer)
    
    # Demonstrate feature clustering
    print("\n🔍 Analyzing learned features...")
    model.eval()
    
    with torch.no_grad():
        sample_batch = next(iter(test_loader))
        sample_images, sample_labels = sample_batch[0][:10], sample_batch[1][:10]
        sample_images = sample_images.to(device)
        
        logits, features = model(sample_images)
        
        # Create graph from features
        G = model.get_feature_similarity_graph(features)
        
        print(f"   Sample batch features shape: {features.shape}")
        print(f"   Feature graph nodes: {G.number_of_nodes()}")
        print(f"   Feature graph edges: {G.number_of_edges()}")
        
        # Compute actual normalized cut
        if G.number_of_edges() > 0:
            try:
                cut_value = model.compute_graph_cut_loss(features, sample_labels.to(device))
                print(f"   Normalized cut value: {cut_value.item():.4f}")
            except Exception as e:
                print(f"   Could not compute cut value: {e}")
    
    print(f"\n✅ Demonstration completed!")
    print(f"📁 Results saved in current directory")


if __name__ == "__main__":
    main()