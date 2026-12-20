import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import pickle
import os

class RegressionModel:
    def __init__(self, d=1024, learning_rate=0.001):
        """
        Regression model: output = tanh(w*x)
        where x = concat(question_embedding, answer_embedding) is 1*2d vector
        w is (2d+1) parameters (includes bias)
        """
        self.d = d
        self.learning_rate = learning_rate
        self.w = None
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': [],
            'epochs': [],
            'time': [],
            'w_trajectory': []  # Store w values at each epoch for t-SNE
        }
    
    def initialize_weights(self, seed=None):
        """Initialize weights randomly"""
        if seed is not None:
            np.random.seed(seed)
        # Initialize w as (2d+1) vector (includes bias)
        self.w = np.random.randn(2 * self.d + 1) * 0.01
    
    def forward(self, x):
        """
        Forward pass: output = tanh(w*x)
        x: (batch_size, 2d) - already concatenated
        w: (2d+1) - includes bias
        """
        # Add bias term: x_bias = [1, x]
        x_bias = np.hstack([np.ones((x.shape[0], 1)), x])
        # w*x: (batch_size, 2d+1) @ (2d+1,) -> (batch_size,)
        output = np.tanh(x_bias @ self.w)
        return output
    
    def compute_loss(self, y_pred, y_true):
        """Mean squared error loss"""
        return np.mean((y_pred - y_true) ** 2)
    
    def compute_accuracy(self, y_pred, y_true):
        """Accuracy: correct predictions / total"""
        # Convert predictions to -1 or +1
        y_pred_binary = np.sign(y_pred)
        return np.mean(y_pred_binary == y_true)
    
    def gradient(self, x, y_pred, y_true):
        """
        Compute gradient of loss w.r.t. w
        Loss = mean((tanh(w*x) - y)^2)
        dL/dw = mean(2*(tanh(w*x) - y) * (1 - tanh(w*x)^2) * x)
        """
        # Add bias term
        x_bias = np.hstack([np.ones((x.shape[0], 1)), x])
        # Derivative of tanh: 1 - tanh^2
        tanh_derivative = 1 - y_pred ** 2
        # Gradient
        grad = np.mean(2 * (y_pred - y_true)[:, np.newaxis] * tanh_derivative[:, np.newaxis] * x_bias, axis=0)
        return grad
    
    def update_weights_gd(self, grad):
        """Gradient Descent update"""
        self.w -= self.learning_rate * grad
    
    def update_weights_sgd(self, grad):
        """Stochastic Gradient Descent update (same as GD for batch)"""
        self.w -= self.learning_rate * grad
    
    def update_weights_adam(self, grad, m, v, t, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """Adam optimizer update"""
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad ** 2
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        self.w -= self.learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        return m, v


def load_data():
    """Load training and test data"""
    # Load training data
    train_questions = pd.read_csv('embeddings/train/embedding_train_questions.csv').values
    train_good_answers = pd.read_csv('embeddings/train/embedding_train_good_answers.csv').values
    train_bad_answers = pd.read_csv('embeddings/train/embedding_train_bad_answers.csv').values
    
    # Load test data
    test_questions = pd.read_csv('embeddings/test/embedding_test_questions.csv').values
    test_good_answers = pd.read_csv('embeddings/test/embedding_test_good_answers.csv').values
    test_bad_answers = pd.read_csv('embeddings/test/embedding_test_bad_answers.csv').values
    
    # Get number of questions (should be 49 based on data)
    n_train_questions = len(train_questions)
    n_test_questions = len(test_questions)
    
    # Create training set: n questions * (1 good + 1 bad) = 2n examples
    train_x = []
    train_y = []
    for i in range(n_train_questions):
        # Good answer: +1
        train_x.append(np.concatenate([train_questions[i], train_good_answers[i]]))
        train_y.append(1.0)
        # Bad answer: -1
        train_x.append(np.concatenate([train_questions[i], train_bad_answers[i]]))
        train_y.append(-1.0)
    
    train_x = np.array(train_x)
    train_y = np.array(train_y)
    
    # Create test set: n questions * (1 good + 1 bad) = 2n examples
    test_x = []
    test_y = []
    for i in range(n_test_questions):
        # Good answer: +1
        test_x.append(np.concatenate([test_questions[i], test_good_answers[i]]))
        test_y.append(1.0)
        # Bad answer: -1
        test_x.append(np.concatenate([test_questions[i], test_bad_answers[i]]))
        test_y.append(-1.0)
    
    test_x = np.array(test_x)
    test_y = np.array(test_y)
    
    return train_x, train_y, test_x, test_y


def train_model(optimizer_type='gd', num_epochs=1000, learning_rate=0.001, 
                initial_seed=0, save_trajectory=True):
    """
    Train model with specified optimizer
    
    optimizer_type: 'gd', 'sgd', or 'adam'
    Returns: model, history dictionary
    """
    # Load data
    train_x, train_y, test_x, test_y = load_data()
    
    # Initialize model
    model = RegressionModel(d=1024, learning_rate=learning_rate)
    model.initialize_weights(seed=initial_seed)
    
    # Initialize optimizer-specific variables
    if optimizer_type == 'adam':
        m = np.zeros(2 * model.d + 1)
        v = np.zeros(2 * model.d + 1)
        t = 0
    
    # Training loop
    start_time = time.time()
    cumulative_time = 0
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        # Forward pass
        train_pred = model.forward(train_x)
        test_pred = model.forward(test_x)
        
        # Compute metrics
        train_loss = model.compute_loss(train_pred, train_y)
        train_acc = model.compute_accuracy(train_pred, train_y)
        test_loss = model.compute_loss(test_pred, test_y)
        test_acc = model.compute_accuracy(test_pred, test_y)
        
        # Store history
        model.history['train_loss'].append(train_loss)
        model.history['train_acc'].append(train_acc)
        model.history['test_loss'].append(test_loss)
        model.history['test_acc'].append(test_acc)
        model.history['epochs'].append(epoch)
        
        # Save w trajectory for t-SNE
        if save_trajectory:
            model.history['w_trajectory'].append(model.w.copy())
        
        # Compute gradient and update weights based on optimizer
        if optimizer_type == 'gd':
            # Full batch gradient descent
            grad = model.gradient(train_x, train_pred, train_y)
            model.update_weights_gd(grad)
        elif optimizer_type == 'sgd':
            # Stochastic gradient descent with mini-batches
            batch_size = 10  # Mini-batch size
            n_samples = len(train_x)
            indices = np.random.permutation(n_samples)
            
            # Process mini-batches
            for i in range(0, n_samples, batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_x = train_x[batch_indices]
                batch_y = train_y[batch_indices]
                batch_pred = model.forward(batch_x)
                grad = model.gradient(batch_x, batch_pred, batch_y)
                model.update_weights_sgd(grad)
        elif optimizer_type == 'adam':
            # Adam optimizer with full batch
            grad = model.gradient(train_x, train_pred, train_y)
            t += 1
            m, v = model.update_weights_adam(grad, m, v, t)
        
        # Track time
        epoch_time = time.time() - epoch_start
        cumulative_time += epoch_time
        model.history['time'].append(cumulative_time)
        
        # Print progress every 100 epochs
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, "
                  f"Train Acc: {train_acc:.4f}, Test Loss: {test_loss:.4f}, "
                  f"Test Acc: {test_acc:.4f}")
    
    total_time = time.time() - start_time
    print(f"Total training time: {total_time:.2f} seconds")
    
    return model, model.history


def plot_train_results(all_histories, optimizer_name, save_dir='result'):
    """
    Plot TRAIN results for 5 different initializations
    Creates: 4 graphs - Time vs Loss, Time vs Accuracy, Epoch vs Loss, Epoch vs Accuracy
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Modern style settings
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except:
        try:
            plt.style.use('seaborn-darkgrid')
        except:
            plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('white')
    
    # Modern color palette for 5 different initializations
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    line_styles = ['-', '-', '-', '-', '-']
    line_widths = [2.5, 2.5, 2.5, 2.5, 2.5]
    
    # Plot 1: Train - Time vs Loss (Top Left)
    ax1 = axes[0, 0]
    for i, history in enumerate(all_histories):
        ax1.plot(history['time'], history['train_loss'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='o', 
                markersize=3, markevery=max(1, len(history['time'])//20))
    ax1.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title(f'TRAIN: Time vs Loss', fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax1.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_linewidth(1.5)
    ax1.spines['bottom'].set_linewidth(1.5)
    
    # Plot 2: Train - Time vs Accuracy (Top Right)
    ax2 = axes[0, 1]
    for i, history in enumerate(all_histories):
        ax2.plot(history['time'], history['train_acc'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='o', 
                markersize=3, markevery=max(1, len(history['time'])//20))
    ax2.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title(f'TRAIN: Time vs Accuracy', fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax2.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_linewidth(1.5)
    ax2.spines['bottom'].set_linewidth(1.5)
    
    # Plot 3: Train - Epoch vs Loss (Bottom Left)
    ax3 = axes[1, 0]
    for i, history in enumerate(all_histories):
        ax3.plot(history['epochs'], history['train_loss'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='o', 
                markersize=3, markevery=max(1, len(history['epochs'])//20))
    ax3.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax3.set_title(f'TRAIN: Epoch vs Loss', fontsize=14, fontweight='bold', pad=15)
    ax3.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax3.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.spines['left'].set_linewidth(1.5)
    ax3.spines['bottom'].set_linewidth(1.5)
    
    # Plot 4: Train - Epoch vs Accuracy (Bottom Right)
    ax4 = axes[1, 1]
    for i, history in enumerate(all_histories):
        ax4.plot(history['epochs'], history['train_acc'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='o', 
                markersize=3, markevery=max(1, len(history['epochs'])//20))
    ax4.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax4.set_title(f'TRAIN: Epoch vs Accuracy', fontsize=14, fontweight='bold', pad=15)
    ax4.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax4.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.spines['left'].set_linewidth(1.5)
    ax4.spines['bottom'].set_linewidth(1.5)
    
    # Add main title
    fig.suptitle(f'{optimizer_name.upper()} Optimizer - TRAIN Results', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(f'{save_dir}/{optimizer_name}_train_results.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved train plots to {save_dir}/{optimizer_name}_train_results.png")


def plot_test_results(all_histories, optimizer_name, save_dir='result'):
    """
    Plot TEST results for 5 different initializations
    Creates: 4 graphs - Time vs Loss, Time vs Accuracy, Epoch vs Loss, Epoch vs Accuracy
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Modern style settings
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except:
        try:
            plt.style.use('seaborn-darkgrid')
        except:
            plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('white')
    
    # Modern color palette for 5 different initializations
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    line_styles = ['-', '-', '-', '-', '-']
    line_widths = [2.5, 2.5, 2.5, 2.5, 2.5]
    
    # Plot 1: Test - Time vs Loss (Top Left)
    ax1 = axes[0, 0]
    for i, history in enumerate(all_histories):
        ax1.plot(history['time'], history['test_loss'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='s', 
                markersize=3, markevery=max(1, len(history['time'])//20))
    ax1.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title(f'TEST: Time vs Loss', fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax1.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_linewidth(1.5)
    ax1.spines['bottom'].set_linewidth(1.5)
    
    # Plot 2: Test - Time vs Accuracy (Top Right)
    ax2 = axes[0, 1]
    for i, history in enumerate(all_histories):
        ax2.plot(history['time'], history['test_acc'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='s', 
                markersize=3, markevery=max(1, len(history['time'])//20))
    ax2.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title(f'TEST: Time vs Accuracy', fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax2.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_linewidth(1.5)
    ax2.spines['bottom'].set_linewidth(1.5)
    
    # Plot 3: Test - Epoch vs Loss (Bottom Left)
    ax3 = axes[1, 0]
    for i, history in enumerate(all_histories):
        ax3.plot(history['epochs'], history['test_loss'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='s', 
                markersize=3, markevery=max(1, len(history['epochs'])//20))
    ax3.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax3.set_title(f'TEST: Epoch vs Loss', fontsize=14, fontweight='bold', pad=15)
    ax3.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax3.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.spines['left'].set_linewidth(1.5)
    ax3.spines['bottom'].set_linewidth(1.5)
    
    # Plot 4: Test - Epoch vs Accuracy (Bottom Right)
    ax4 = axes[1, 1]
    for i, history in enumerate(all_histories):
        ax4.plot(history['epochs'], history['test_acc'], 
                color=colors[i], alpha=0.85, linewidth=line_widths[i],
                linestyle=line_styles[i], label=f'Init {i+1}', marker='s', 
                markersize=3, markevery=max(1, len(history['epochs'])//20))
    ax4.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax4.set_title(f'TEST: Epoch vs Accuracy', fontsize=14, fontweight='bold', pad=15)
    ax4.legend(loc='best', fontsize=10, framealpha=0.9, shadow=True)
    ax4.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.spines['left'].set_linewidth(1.5)
    ax4.spines['bottom'].set_linewidth(1.5)
    
    # Add main title
    fig.suptitle(f'{optimizer_name.upper()} Optimizer - TEST Results', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(f'{save_dir}/{optimizer_name}_test_results.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved test plots to {save_dir}/{optimizer_name}_test_results.png")


def main():
    """Main function to train models and generate plots"""
    optimizers = ['gd', 'sgd', 'adam']
    num_initializations = 5
    num_epochs = 1000
    learning_rate = 0.001
    
    # Create result directories
    os.makedirs('result', exist_ok=True)
    os.makedirs('result/Part_A', exist_ok=True)
    
    # Train models for each optimizer
    for optimizer in optimizers:
        print(f"\n{'='*60}")
        print(f"Training with {optimizer.upper()} optimizer")
        print(f"{'='*60}")
        
        all_histories = []
        all_trajectories = []
        
        for init_seed in range(num_initializations):
            print(f"\nInitialization {init_seed + 1}/{num_initializations}")
            model, history = train_model(
                optimizer_type=optimizer,
                num_epochs=num_epochs,
                learning_rate=learning_rate,
                initial_seed=init_seed,
                save_trajectory=True
            )
            all_histories.append(history)
            all_trajectories.append(history['w_trajectory'])
        
        # Plot train and test results separately
        plot_train_results(all_histories, optimizer, save_dir='result/Part_A')
        plot_test_results(all_histories, optimizer, save_dir='result/Part_A')
        
        # Save trajectories for t-SNE visualization
        with open(f'result/{optimizer}_trajectories.pkl', 'wb') as f:
            pickle.dump(all_trajectories, f)
        
        print(f"\nSaved trajectories to result/{optimizer}_trajectories.pkl")


if __name__ == '__main__':
    main()

