                          

import os

import time

import warnings





class FileBaton:

    



    def __init__(self, lock_file_path, wait_seconds=0.1, warn_after_seconds=None):

        

        self.lock_file_path = lock_file_path

        self.wait_seconds = wait_seconds

        self.fd = None

        self.warn_after_seconds = warn_after_seconds



    def try_acquire(self):

        

        try:

            self.fd = os.open(self.lock_file_path, os.O_CREAT | os.O_EXCL)

            return True

        except FileExistsError:

            return False



    def wait(self):

        

        has_warned = False



        start_time = time.time()

        while os.path.exists(self.lock_file_path):

            time.sleep(self.wait_seconds)



            if self.warn_after_seconds is not None:

                if time.time() - start_time > self.warn_after_seconds and not has_warned:

                    warnings.warn(f'Waited on lock file "{self.lock_file_path}" for '

                                  f'{self.warn_after_seconds} seconds.')

                    has_warned = True



    def release(self):

        

        if self.fd is not None:

            os.close(self.fd)



        os.remove(self.lock_file_path)

