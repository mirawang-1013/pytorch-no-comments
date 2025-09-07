                                      



from package.package_a.test_all_leaf_modules_tracer import (              

    TestAllLeafModulesTracer,

)

from package.package_a.test_nn_module import TestNnModule              

from package.test_analyze import TestAnalyze              

from package.test_dependency_api import TestDependencyAPI              

from package.test_dependency_hooks import TestDependencyHooks              

from package.test_digraph import TestDiGraph              

from package.test_directory_reader import DirectoryReaderTest              

from package.test_glob_group import TestGlobGroup              

from package.test_importer import TestImporter              

from package.test_load_bc_packages import TestLoadBCPackages              

from package.test_mangling import TestMangling              

from package.test_misc import TestMisc              

from package.test_model import ModelTest              

from package.test_package_fx import TestPackageFX              

from package.test_package_script import TestPackageScript              

from package.test_repackage import TestRepackage              

from package.test_resources import TestResources              

from package.test_save_load import TestSaveLoad              





if __name__ == "__main__":

    from torch.testing._internal.common_utils import run_tests



    run_tests()

