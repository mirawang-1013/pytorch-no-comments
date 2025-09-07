                              



import sys



import pytest



import torch._numpy as tnp





def pytest_configure(config):

    config.addinivalue_line("markers", "slow: very slow tests")





def pytest_addoption(parser):

    parser.addoption("--runslow", action="store_true", help="run slow tests")

    parser.addoption("--nonp", action="store_true", help="error when NumPy is accessed")





class Inaccessible:

    def __getattribute__(self, attr):

        raise RuntimeError(f"Using --nonp but accessed np.{attr}")





def pytest_sessionstart(session):

    if session.config.getoption("--nonp"):

        sys.modules["numpy"] = Inaccessible()





def pytest_generate_tests(metafunc):

    

    np_params = [tnp]



    try:

        import numpy as np

    except ImportError:

        pass

    else:

        if not isinstance(np, Inaccessible):                        

            np_params.append(np)



    if "np" in metafunc.fixturenames:

        metafunc.parametrize("np", np_params)





def pytest_collection_modifyitems(config, items):

    if not config.getoption("--runslow"):

        skip_slow = pytest.mark.skip(reason="slow test, use --runslow to run")

        for item in items:

            if "slow" in item.keywords:

                item.add_marker(skip_slow)

