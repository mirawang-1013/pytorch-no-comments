                     

import sys

from pathlib import Path





sys.path.append(str(Path(__file__).absolute().parents[1]))



from train_decision import AHTrainDecisionTree



from torch._inductor.autoheuristic.autoheuristic_utils import mixed_mm_operations





class AHTrainDecisionTreeMixedMM(AHTrainDecisionTree):

    def __init__(self):

        super().__init__()



    def add_new_features(self, results):

        ops = mixed_mm_operations()

        added_categorical_features = []

        for op in ops:

            results[op.name] = results.apply(op.func, axis=1)

            if op.is_categorical:

                added_categorical_features.append(op.name)

        return (results, added_categorical_features)



    def get_default_config(self, row):

        return "extern_fallback_mixed_mm"



    def get_allowed_wrong_prediction_pct(self):

                                              

                                                                      

        return 1.0



    def get_test_and_val_size(self):

        return (0.01, 0.19)



    def is_unsafe_leaf(self, row, predicted_config, choice2time):

        if predicted_config not in choice2time:

                                                              

            return False

        predicted_time = choice2time[predicted_config]

        fallback_time = choice2time[self.get_default_config(row)]

                                                                                                  

                                                                                                         

                                                            

        return 1.05 * fallback_time < predicted_time



    def get_grid_search_values(self):

                                                                             

                                                                                                           

        return {"max_depth": [5], "min_samples_leaf": [0.01], "criterion": ["entropy"]}





if __name__ == "__main__":

    train = AHTrainDecisionTreeMixedMM()

    train.generate_heuristic()

