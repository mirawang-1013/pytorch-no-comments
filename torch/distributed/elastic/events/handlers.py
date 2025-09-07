                      



                                                  

                      

 

                                                                       

                                                         



import logging





_log_handlers: dict[str, logging.Handler] = {

    "console": logging.StreamHandler(),

    "dynamic_rendezvous": logging.NullHandler(),

    "null": logging.NullHandler(),

}





def get_logging_handler(destination: str = "null") -> logging.Handler:

    global _log_handlers

    return _log_handlers[destination]

