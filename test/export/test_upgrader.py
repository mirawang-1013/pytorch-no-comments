                              



import json



import torch

from torch.testing._internal.common_utils import TestCase





class TestUpgrader(TestCase):

    def setUp(self) -> None:

                                                

        torch._C._export.register_example_upgraders()



    def tearDown(self) -> None:

                                       

        torch._C._export.deregister_example_upgraders()



    def test_nn_module_stack_transformation_from_v0(self):

        



                                                                   

                                                                    

        mock_json = {

            "schema_version": {"major": 0, "minor": 0},

            "graph_module": {

                "graph": {

                    "nodes": [

                        {

                            "target": "aten.add.Tensor",

                            "inputs": [],

                            "outputs": [],

                            "metadata": {

                                "nn_module_stack": "original_stack_info",

                                "other_field": "some_value",

                            },

                        },

                        {

                            "target": "aten.mul.Tensor",

                            "inputs": [],

                            "outputs": [],

                            "metadata": {

                                "nn_module_stack": "another_stack",

                                "stack_trace": "some trace",

                            },

                        },

                    ]

                }

            },

        }



                                                    

        serialized_json = json.dumps(mock_json)

        upgraded_json_str = torch._C._export.upgrade(serialized_json, 2)

        upgraded_json = json.loads(upgraded_json_str)



                                                                                                        

        self.assertEqual(upgraded_json["schema_version"]["major"], 2)

        self.assertEqual(upgraded_json["schema_version"]["minor"], 0)



                                                                    

        nodes = upgraded_json["graph_module"]["graph"]["nodes"]



                          

        first_node_metadata = nodes[0]["metadata"]

        nn_stack = first_node_metadata["nn_module_stack"]

        self.assertIsInstance(nn_stack, str)

        self.assertEqual(nn_stack, "test_upgrader_original_stack_info")

                                            

        self.assertEqual(first_node_metadata["other_field"], "some_value")



                           

        second_node_metadata = nodes[1]["metadata"]

        nn_stack2 = second_node_metadata["nn_module_stack"]

        self.assertIsInstance(nn_stack2, str)

        self.assertEqual(nn_stack2, "test_upgrader_another_stack")

                                            

        self.assertEqual(second_node_metadata["stack_trace"], "some trace")



    def test_nn_module_stack_error_handling_invalid_type(self):

        



                                                    

        mock_json_invalid_type = {

            "schema_version": {"major": 0, "minor": 0},

            "graph_module": {

                "graph": {

                    "nodes": [

                        {

                            "target": "aten.add.Tensor",

                            "inputs": [],

                            "outputs": [],

                            "metadata": {

                                "nn_module_stack": 42                             

                            },

                        }

                    ]

                }

            },

        }



        with self.assertRaisesRegex(

            RuntimeError,

            "Error in upgrader 'version_0_upgrader_registered'",

        ):

            serialized_json = json.dumps(mock_json_invalid_type)

            torch._C._export.upgrade(serialized_json, 2)



    def test_nodes_without_metadata_handled_gracefully(self):

        



        mock_json = {

            "schema_version": {"major": 0, "minor": 0},

            "graph_module": {

                "graph": {

                    "nodes": [

                        {

                            "target": "aten.add.Tensor",

                            "inputs": [],

                            "outputs": [],

                                               

                        },

                        {

                            "target": "aten.mul.Tensor",

                            "inputs": [],

                            "outputs": [],

                            "metadata": {

                                "stack_trace": "some trace"

                                                          

                            },

                        },

                    ]

                }

            },

        }



                                   

        serialized_json = json.dumps(mock_json)

        upgraded_json_str = torch._C._export.upgrade(serialized_json, 2)

        upgraded_json = json.loads(upgraded_json_str)



                                                                                                        

        self.assertEqual(upgraded_json["schema_version"]["major"], 2)

        self.assertEqual(upgraded_json["schema_version"]["minor"], 0)



                                    

        nodes = upgraded_json["graph_module"]["graph"]["nodes"]

        self.assertEqual(len(nodes), 2)



                                            

        self.assertNotIn("metadata", nodes[0])



                                                    

        self.assertEqual(nodes[1]["metadata"]["stack_trace"], "some trace")

        self.assertNotIn("nn_module_stack", nodes[1]["metadata"])



    def test_field_renaming_chain_from_v0_complete(self):

        



        mock_json = {

            "schema_version": {"major": 0, "minor": 0},

            "graph_module": {

                "graph": {

                    "inputs": [],

                    "outputs": [],

                    "nodes": [

                        {

                            "target": "aten.add.Tensor",

                            "inputs": [],

                            "outputs": [],

                            "metadata": {"nn_module_stack": "test_stack"},

                        }

                    ],

                    "old_test_field": "original_value",

                    "existing_field": "existing_value",

                }

            },

        }



                                                    

        serialized_json = json.dumps(mock_json)

        upgraded_json_str = torch._C._export.upgrade(serialized_json, 2)

        upgraded_json = json.loads(upgraded_json_str)



                                                                                                        

        self.assertEqual(upgraded_json["schema_version"]["major"], 2)

        self.assertEqual(upgraded_json["schema_version"]["minor"], 0)



                                                                                                   

        graph = upgraded_json["graph_module"]["graph"]

        self.assertIn("new_test_field2", graph)

        self.assertEqual(graph["new_test_field2"], "original_value")

        self.assertNotIn("old_test_field", graph)

        self.assertNotIn("new_test_field", graph)



                                              

        self.assertEqual(graph["existing_field"], "existing_value")

        self.assertIn("inputs", graph)

        self.assertIn("outputs", graph)

        self.assertIn("nodes", graph)



                                                                            

        nodes = graph["nodes"]

        self.assertEqual(

            nodes[0]["metadata"]["nn_module_stack"], "test_upgrader_test_stack"

        )



    def test_field_renaming_chain_from_v0_missing_field(self):

        



        mock_json = {

            "schema_version": {"major": 0, "minor": 0},

            "graph_module": {

                "graph": {

                    "inputs": [],

                    "outputs": [],

                    "nodes": [],

                    "existing_field": "existing_value",

                }

            },

        }



                                                    

        serialized_json = json.dumps(mock_json)

        upgraded_json_str = torch._C._export.upgrade(serialized_json, 2)

        upgraded_json = json.loads(upgraded_json_str)



                                                                                                        

        self.assertEqual(upgraded_json["schema_version"]["major"], 2)

        self.assertEqual(upgraded_json["schema_version"]["minor"], 0)



                                                                                    

        graph = upgraded_json["graph_module"]["graph"]

        self.assertNotIn("new_test_field2", graph)

        self.assertNotIn("new_test_field", graph)

        self.assertNotIn("old_test_field", graph)



                                              

        self.assertEqual(graph["existing_field"], "existing_value")

        self.assertIn("inputs", graph)

        self.assertIn("outputs", graph)

        self.assertIn("nodes", graph)



    def test_field_renaming_from_v1_partial_chain(self):

        



        mock_json = {

            "schema_version": {"major": 1, "minor": 0},

            "graph_module": {

                "graph": {

                    "inputs": [],

                    "outputs": [],

                    "nodes": [],

                    "new_test_field": "test_value",

                    "existing_field": "existing_value",

                }

            },

        }



                                                    

        serialized_json = json.dumps(mock_json)

        upgraded_json_str = torch._C._export.upgrade(serialized_json, 2)

        upgraded_json = json.loads(upgraded_json_str)



                                                                                                

        self.assertEqual(upgraded_json["schema_version"]["major"], 2)

        self.assertEqual(upgraded_json["schema_version"]["minor"], 0)



                                                              

        graph = upgraded_json["graph_module"]["graph"]

        self.assertIn("new_test_field2", graph)

        self.assertEqual(graph["new_test_field2"], "test_value")

        self.assertNotIn("new_test_field", graph)



                                              

        self.assertEqual(graph["existing_field"], "existing_value")

        self.assertIn("inputs", graph)

        self.assertIn("outputs", graph)

        self.assertIn("nodes", graph)





if __name__ == "__main__":

    from torch._dynamo.test_case import run_tests



    run_tests()

