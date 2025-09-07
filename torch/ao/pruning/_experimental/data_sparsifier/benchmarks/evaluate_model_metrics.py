                          

import argparse



import numpy as np                        

import pandas as pd                        

import sklearn                        

from dlrm_s_pytorch import unpack_batch                        

from dlrm_utils import (                        

    dlrm_wrap,

    fetch_model,

    make_test_data_loader,

)



import torch





def inference_and_evaluation(dlrm, test_dataloader, device):

    

    nbatches = len(test_dataloader)

    scores = []

    targets = []



    for i, testBatch in enumerate(test_dataloader):

                                                                     

        if nbatches > 0 and i >= nbatches:

            break



        X_test, lS_o_test, lS_i_test, T_test, _, _ = unpack_batch(testBatch)

                      

        X_test, lS_o_test, lS_i_test = dlrm_wrap(

            X_test, lS_o_test, lS_i_test, device, ndevices=1

        )



        Z_test = dlrm(X_test, lS_o_test, lS_i_test)

        S_test = Z_test.detach().cpu().numpy()               

        T_test = T_test.detach().cpu().numpy()               

        scores.append(S_test)

        targets.append(T_test)



    scores = np.concatenate(scores, axis=0)

    targets = np.concatenate(targets, axis=0)

    metrics = {

        "recall": lambda y_true, y_score: sklearn.metrics.recall_score(

            y_true=y_true, y_pred=np.round(y_score)

        ),

        "precision": lambda y_true, y_score: sklearn.metrics.precision_score(

            y_true=y_true, y_pred=np.round(y_score)

        ),

        "f1": lambda y_true, y_score: sklearn.metrics.f1_score(

            y_true=y_true, y_pred=np.round(y_score)

        ),

        "ap": sklearn.metrics.average_precision_score,

        "roc_auc": sklearn.metrics.roc_auc_score,

        "accuracy": lambda y_true, y_score: sklearn.metrics.accuracy_score(

            y_true=y_true, y_pred=np.round(y_score)

        ),

        "log_loss": lambda y_true, y_score: sklearn.metrics.log_loss(

            y_true=y_true, y_pred=y_score

        ),

    }



    all_metrics = {}

    for metric_name, metric_function in metrics.items():

        all_metrics[metric_name] = round(metric_function(targets, scores), 3)



    return all_metrics





def evaluate_metrics(test_dataloader, sparse_model_metadata):

    

    metadata = pd.read_csv(sparse_model_metadata)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")



    metrics_dict: dict[str, list] = {

        "norm": [],

        "sparse_block_shape": [],

        "sparsity_level": [],

        "precision": [],

        "recall": [],

        "f1": [],

        "roc_auc": [],

        "accuracy": [],

        "log_loss": [],

    }



    for _, row in metadata.iterrows():

        norm, sbs, sl = row["norm"], row["sparse_block_shape"], row["sparsity_level"]

        model_path = row["path"]

        model = fetch_model(model_path, device)



        model_metrics = inference_and_evaluation(model, test_dataloader, device)

        key = f"{norm}_{sbs}_{sl}"

        print(key, "=", model_metrics)



        metrics_dict["norm"].append(norm)

        metrics_dict["sparse_block_shape"].append(sbs)

        metrics_dict["sparsity_level"].append(sl)



        for key, value in model_metrics.items():

            if key in metrics_dict:

                metrics_dict[key].append(value)



    sparse_model_metrics = pd.DataFrame(metrics_dict)

    print(sparse_model_metrics)



    filename = "sparse_model_metrics.csv"

    sparse_model_metrics.to_csv(filename, index=False)

    print(f"Model metrics file saved to {filename}")





if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--raw-data-file", "--raw_data_file", type=str)

    parser.add_argument("--processed-data-file", "--processed_data_file", type=str)

    parser.add_argument("--sparse-model-metadata", "--sparse_model_metadata", type=str)



    args = parser.parse_args()



                            

    test_dataloader = make_test_data_loader(

        args.raw_data_file, args.processed_data_file

    )



                      

    evaluate_metrics(test_dataloader, args.sparse_model_metadata)

