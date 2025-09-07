                          

from collections import OrderedDict, OrderedDict as OrdDict

from typing import Any



import torch





                       

got_tabulate = True

try:

    from tabulate import tabulate

except ImportError:

    got_tabulate = False





                                          

got_matplotlib = True

try:

    import matplotlib.pyplot as plt

except ImportError:

    got_matplotlib = False





class ModelReportVisualizer:

    



                         

    TABLE_TENSOR_KEY = "tensor_level_info"

    TABLE_CHANNEL_KEY = "channel_level_info"



                               

    NUM_NON_FEATURE_TENSOR_HEADERS = 2

    NUM_NON_FEATURE_CHANNEL_HEADERS = 3



                                       

    CHANNEL_NUM_INDEX = 2



    def __init__(self, generated_reports: OrderedDict[str, Any]):

        

        self.generated_reports = generated_reports



    def get_all_unique_module_fqns(self) -> set[str]:

        

                                              

        return set(self.generated_reports.keys())



    def get_all_unique_feature_names(

        self, plottable_features_only: bool = True

    ) -> set[str]:

        

        unique_feature_names = set()

        for module_fqn in self.generated_reports:

                                      

            feature_dict: dict[str, Any] = self.generated_reports[module_fqn]



                                   

            for feature_name in feature_dict:

                                                                    

                if (

                    not plottable_features_only

                    or type(feature_dict[feature_name]) == torch.Tensor

                ):

                    unique_feature_names.add(feature_name)



                                                         

        return unique_feature_names



    def _get_filtered_data(

        self, feature_filter: str, module_fqn_filter: str

    ) -> OrderedDict[str, Any]:

        

                            

        filtered_dict: OrderedDict[str, Any] = OrdDict()



        for module_fqn in self.generated_reports:

                                          

            if module_fqn_filter == "" or module_fqn_filter in module_fqn:

                                                                   

                filtered_dict[module_fqn] = {}

                module_reports = self.generated_reports[module_fqn]

                for feature_name in module_reports:

                                                                         

                    if feature_filter == "" or feature_filter in feature_name:

                        filtered_dict[module_fqn][feature_name] = module_reports[

                            feature_name

                        ]



                                                                 



        return filtered_dict



    def _generate_tensor_table(

        self,

        filtered_data: OrderedDict[str, dict[str, Any]],

        tensor_features: list[str],

    ) -> tuple[list, list]:

        

                                                     

        tensor_table: list[list[Any]] = []

        tensor_headers: list[str] = []



                                                                    

        if len(tensor_features) > 0:

                                     

            for index, module_fqn in enumerate(filtered_data):

                                                        

                tensor_table_row = [index, module_fqn]

                for feature in tensor_features:

                                                                



                    if feature in filtered_data[module_fqn]:

                                                           

                        feature_val = filtered_data[module_fqn][feature]

                    else:

                                                       

                        feature_val = "Not Applicable"



                                                             

                    if isinstance(feature_val, torch.Tensor):

                        feature_val = feature_val.item()



                                                  

                    tensor_table_row.append(feature_val)



                tensor_table.append(tensor_table_row)



                                                                                

        if len(tensor_table) != 0:

            tensor_headers = ["idx", "layer_fqn"] + tensor_features



        return (tensor_headers, tensor_table)



    def _generate_channels_table(

        self,

        filtered_data: OrderedDict[str, Any],

        channel_features: list[str],

        num_channels: int,

    ) -> tuple[list, list]:

        

                                                                    

        channel_table: list[list[Any]] = []

        channel_headers: list[str] = []



                                                       

        channel_table_entry_counter: int = 0



        if len(channel_features) > 0:

                                         

            for module_fqn in filtered_data:

                                              

                for channel in range(num_channels):

                                                       

                    new_channel_row = [channel_table_entry_counter, module_fqn, channel]

                    for feature in channel_features:

                        if feature in filtered_data[module_fqn]:

                                                               

                            feature_val = filtered_data[module_fqn][feature][channel]

                        else:

                                                           

                            feature_val = "Not Applicable"



                                                                 

                        if type(feature_val) is torch.Tensor:

                            feature_val = feature_val.item()



                                                           

                        new_channel_row.append(feature_val)



                                                                  

                    channel_table.append(new_channel_row)

                    channel_table_entry_counter += 1



                                                                                

        if len(channel_table) != 0:

            channel_headers = ["idx", "layer_fqn", "channel"] + channel_features



        return (channel_headers, channel_table)



    def generate_filtered_tables(

        self, feature_filter: str = "", module_fqn_filter: str = ""

    ) -> dict[str, tuple[list, list]]:

        

                                     

        filtered_data: OrderedDict[str, Any] = self._get_filtered_data(

            feature_filter, module_fqn_filter

        )



                                                       

        tensor_features: set[str] = set()

        channel_features: set[str] = set()



                                                      

        num_channels: int = 0



        for module_fqn in filtered_data:

            for feature_name in filtered_data[module_fqn]:

                                                        

                feature_data = filtered_data[module_fqn][feature_name]



                                              

                is_tensor: bool = isinstance(feature_data, torch.Tensor)

                is_not_zero_dim: bool = is_tensor and len(feature_data.shape) != 0



                if is_not_zero_dim or isinstance(feature_data, list):

                                             

                    channel_features.add(feature_name)

                    num_channels = len(feature_data)

                else:

                                         

                    tensor_features.add(feature_name)



                                                   

        tensor_features_list: list[str] = sorted(tensor_features)

        channel_features_list: list[str] = sorted(channel_features)



                             

        tensor_headers, tensor_table = self._generate_tensor_table(

            filtered_data, tensor_features_list

        )



                              

        channel_headers, channel_table = self._generate_channels_table(

            filtered_data, channel_features_list, num_channels

        )



                                                   

        table_dict = {

            self.TABLE_TENSOR_KEY: (tensor_headers, tensor_table),

            self.TABLE_CHANNEL_KEY: (channel_headers, channel_table),

        }



                               

        return table_dict



    def generate_table_visualization(

        self, feature_filter: str = "", module_fqn_filter: str = ""

    ):

        

                                

        if not got_tabulate:

            print("Make sure to install tabulate and try again.")

            return None



                                                                

        table_dict = self.generate_filtered_tables(feature_filter, module_fqn_filter)

        tensor_headers, tensor_table = table_dict[self.TABLE_TENSOR_KEY]

        channel_headers, channel_table = table_dict[self.TABLE_CHANNEL_KEY]



                                               

                                                       

                                                 

        table_str = ""

                                                                        

                                                           

                                                                                       

        if len(tensor_headers) > self.NUM_NON_FEATURE_TENSOR_HEADERS:

                                                                                          

            table_str += "Tensor Level Information \n"

            table_str += tabulate(tensor_table, headers=tensor_headers)

        if len(channel_headers) > self.NUM_NON_FEATURE_CHANNEL_HEADERS:

                                                                                           

            table_str += "\n\n Channel Level Information \n"

            table_str += tabulate(channel_table, headers=channel_headers)



                                              

        if table_str == "":

            table_str = "No data points to generate table with."



        print(table_str)



    def _get_plottable_data(

        self, feature_filter: str, module_fqn_filter: str

    ) -> tuple[list, list[list], bool]:

        

                                                                

        table_dict = self.generate_filtered_tables(feature_filter, module_fqn_filter)

        tensor_headers, tensor_table = table_dict[self.TABLE_TENSOR_KEY]

        channel_headers, channel_table = table_dict[self.TABLE_CHANNEL_KEY]



                                                              

                                                     

        tensor_info_features_count = (

            len(tensor_headers) - ModelReportVisualizer.NUM_NON_FEATURE_TENSOR_HEADERS

        )

        channel_info_features_count = (

            len(channel_headers) - ModelReportVisualizer.NUM_NON_FEATURE_CHANNEL_HEADERS

        )



                                             

        is_valid_per_tensor_plot: bool = tensor_info_features_count == 1

        is_valid_per_channel_plot: bool = channel_info_features_count == 1



                                                                           

        feature_column_offset = ModelReportVisualizer.NUM_NON_FEATURE_TENSOR_HEADERS

        table = tensor_table



                                                                   

        if is_valid_per_channel_plot:

            feature_column_offset = (

                ModelReportVisualizer.NUM_NON_FEATURE_CHANNEL_HEADERS

            )

            table = channel_table



        x_data: list = []

        y_data: list[list] = []

                                                                        

        if is_valid_per_tensor_plot:

            for table_row_num, row in enumerate(table):

                                       

                x_val_to_append = table_row_num

                                                                               

                tensor_feature_index = feature_column_offset

                row_value = row[tensor_feature_index]

                if not type(row_value) == str:

                    x_data.append(x_val_to_append)

                    y_data.append(row_value)

        elif is_valid_per_channel_plot:

                                                   

                                              

            num_channels: int = max(row[self.CHANNEL_NUM_INDEX] for row in table) + 1



                                            

            y_data.extend([] for _ in range(num_channels))



            for table_row_num, row in enumerate(table):

                                       

                x_val_to_append = table_row_num

                current_channel = row[

                    self.CHANNEL_NUM_INDEX

                ]                                   

                new_module_index: int = table_row_num // num_channels

                x_val_to_append = new_module_index



                                                                               

                tensor_feature_index = feature_column_offset

                row_value = row[tensor_feature_index]

                if not type(row_value) == str:

                                                               

                    if len(x_data) == 0 or x_data[-1] != x_val_to_append:

                        x_data.append(x_val_to_append)



                                                   

                    y_data[current_channel].append(row_value)

        else:

                                              

            error_str = "Make sure to pick only a single feature with your filter to plot a graph."

            error_str += " We recommend calling get_all_unique_feature_names() to find unique feature names."

            error_str += " Pick one of those features to plot."

            raise ValueError(error_str)



                                                        

        return (x_data, y_data, is_valid_per_channel_plot)



    def generate_plot_visualization(

        self, feature_filter: str, module_fqn_filter: str = ""

    ):

        

                                                                                 

        if not got_matplotlib:

            print("make sure to install matplotlib and try again.")

            return None



                                                 

        x_data, y_data, data_per_channel = self._get_plottable_data(

            feature_filter, module_fqn_filter

        )



                                                          

        ax = plt.subplot()

        ax.set_ylabel(feature_filter)

        ax.set_title(feature_filter + " Plot")

        plt.xticks(x_data)                                     



        if data_per_channel:

            ax.set_xlabel("First idx of module")

                                    

                                                                      

            num_modules = len(

                y_data[0]

            )                                                   

            num_channels = len(

                y_data

            )                                                              



            avg_vals = [

                sum(y_data[:][index]) / num_channels for index in range(num_modules)

            ]



                                               

            ax.plot(

                x_data, avg_vals, label=f"Average Value Across {num_channels} Channels"

            )

            ax.legend(loc="upper right")

        else:

            ax.set_xlabel("idx")

            ax.plot(x_data, y_data)



                                

        plt.show()



    def generate_histogram_visualization(

        self, feature_filter: str, module_fqn_filter: str = "", num_bins: int = 10

    ):

        

                                                                                 

        if not got_matplotlib:

            print("make sure to install matplotlib and try again.")

            return None



                                                 

        _x_data, y_data, data_per_channel = self._get_plottable_data(

            feature_filter, module_fqn_filter

        )



                                                               

                                                          

        ax = plt.subplot()

        ax.set_xlabel(feature_filter)

        ax.set_ylabel("Frequency")

        ax.set_title(feature_filter + " Histogram")



        if data_per_channel:

                                    

                                  

            all_data = []

            for channel_info in y_data:

                all_data.extend(channel_info)



            _val, bins, _ = plt.hist(

                all_data,

                bins=num_bins,

                stacked=True,

                rwidth=0.8,

            )

            plt.xticks(bins)

        else:

            _val, bins, _ = plt.hist(

                y_data,

                bins=num_bins,

                stacked=False,

                rwidth=0.8,

            )

            plt.xticks(bins)



        plt.show()

