         



import argparse

import logging



from cli.build_cli.register_build import register_build_commands

from cli.lib.common.logger import setup_logging

from cli.test_cli.register_test import register_test_commands





logger = logging.getLogger(__name__)





def main():

                             

    parser = argparse.ArgumentParser(description="Lumos CLI")

    subparsers = parser.add_subparsers(dest="command", required=True)

    parser.add_argument(

        "--log-level", default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)"

    )



                                        

    register_build_commands(subparsers)

    register_test_commands(subparsers)



                                                 

    args = parser.parse_args()



                          

    setup_logging(getattr(logging, args.log_level.upper(), logging.INFO))

    logger.debug("Parsed args: %s", args)



    if hasattr(args, "func"):

        args.func(args)

    else:

        parser.print_help()





if __name__ == "__main__":

    main()

