                                                 





from torch.distributed.checkpoint._experimental.types import RankInfo, STATE_DICT

from torch.testing._internal.common_utils import run_tests, TestCase





class TestRankInfo(TestCase):

    def test_rank_info_initialization(self):

        

                                                        

        rank_info = RankInfo(

            global_rank=0,

            global_world_size=4,

        )



                                                      

        self.assertEqual(rank_info.global_rank, 0)

        self.assertEqual(rank_info.global_world_size, 4)



    def test_rank_info_default_initialization(self):

        

                                                                  

        rank_info = RankInfo(

            global_rank=0,

            global_world_size=1,

        )



                                                      

        self.assertEqual(rank_info.global_rank, 0)

        self.assertEqual(rank_info.global_world_size, 1)



    def test_state_dict_type_alias(self):

        

                                   

        state_dict = {"model": {"weight": [1, 2, 3]}, "optimizer": {"lr": 0.01}}



                                                                         

        state_dict_var: STATE_DICT = state_dict

        self.assertEqual(state_dict_var, state_dict)





if __name__ == "__main__":

    run_tests()

