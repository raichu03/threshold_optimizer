import yaml
import numpy as np
from sklearn.metrics import f1_score

class AdjustThreshold:

    def __init__(self, config_file='model_config.yaml'):
        self._min_sample = 10
        self._min_f1_improvement = 0.01
        self._max_step_improvement = 0.05
        self._hysteresis_delta = 0.02
        self._lower_bound = 0.15
        self._upper_bound = 0.95
        self._config_file = config_file
        try:
            with open(self._config_file, 'x') as f:
                yaml.dump({'model': {'prediction_threshold': 0.5}}, f, sort_keys=False)
        except FileExistsError:
            pass
    
    def current_threshold(self):
        """
        Reads the current prediction threshold from the config file.
        """
        try:
            with open(self._config_file, 'r') as f:
                config = yaml.safe_load(f)
                return config.get('model', {}).get('prediction_threshold', 0.5)
        except FileNotFoundError:
            print(f"Configuration file not found: {self._config_file}. Using default threshold.")
            return 0.5
        
    def update_threshold(self, new_threshold):
        """
        Updates the prediction threshold in the config file.
        """

        try:
            with open(self._config_file, 'r') as f:
                config = yaml.safe_load(f) or {'model': {}}
        except FileNotFoundError:
            config = {'model': {}}
            print(f"Configuration file not found: {self._config_file}. Creating new file.")

        config['model']['prediction_threshold'] = float(f"{new_threshold:.4f}")
        
        with open(self._config_file, 'w') as f:
            yaml.dump(config, f, sort_keys=False)
        
        print(f"Updated threshold to {new_threshold:.4f} in {self._config_file}.")
    
    def find_optimal_threshold(self, y_true, y_scores):
        """
        Calculates the optimal threshold by maximizing the F1-score.
        
        Returns:
            float: The threshold that yields the highest F1-score.
        """
        n_samples = len(y_true)
        if n_samples < self._min_sample:
            return self.current_threshold()
        
        current_threshold = self.current_threshold()
        current_predictions = (y_scores >= current_threshold).astype(int)
        current_f1 = f1_score(y_true, current_predictions, zero_division=0)

        best_f1_score = -1
        best_threshold = 0.5

        for threshold in [i/100 for i in range(1, 100)]:
            predictions = (y_scores >= threshold).astype(int)
            f1 = f1_score(y_true, predictions, zero_division=0)
            
            if f1 > best_f1_score:
                best_f1_score = f1
                best_threshold = threshold
        
        if best_f1_score - current_f1 < self._min_f1_improvement:
            return current_threshold
        
        if abs(best_threshold - current_threshold) < self._min_f1_improvement:
            return current_threshold
        
        step_change = best_threshold - current_threshold
        clamped_threshold = current_threshold + np.sign(step_change) * self._max_step_improvement
        new_threshold = np.clip(clamped_threshold, self._lower_bound, self._upper_bound)

        return new_threshold