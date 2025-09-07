                          

                                                  

                      

 

                                                                       

                                                         



import datetime

import random

import time

from base64 import b64decode, b64encode

from typing import Optional



                                                                      

from torch.distributed import Store





try:

    import etcd                        

except ModuleNotFoundError:

    from . import _etcd_stub as etcd





                                                                 

                                                                            

def cas_delay():

    time.sleep(random.uniform(0, 0.1))





                                                              

class EtcdStore(Store):

    



    def __init__(

        self,

        etcd_client,

        etcd_store_prefix,

                                                   

        timeout: Optional[datetime.timedelta] = None,

    ):

        super().__init__()                                   



        self.client = etcd_client

        self.prefix = etcd_store_prefix



        if timeout is not None:

            self.set_timeout(timeout)



        if not self.prefix.endswith("/"):

            self.prefix += "/"



    def set(self, key, value):

        

        self.client.set(key=self.prefix + self._encode(key), value=self._encode(value))



    def get(self, key) -> bytes:

        

        b64_key = self.prefix + self._encode(key)

        kvs = self._try_wait_get([b64_key])



        if kvs is None:

            raise LookupError(f"Key {key} not found in EtcdStore")



        return self._decode(kvs[b64_key])



    def add(self, key, num: int) -> int:

        

        b64_key = self._encode(key)

                                                                                

        try:

                                                               

            node = self.client.write(

                key=self.prefix + b64_key,

                value=self._encode(str(num)),                

                prevExist=False,

            )

            return int(self._decode(node.value))

        except etcd.EtcdAlreadyExist:

            pass



        while True:

                                                                           

                                           

            node = self.client.get(key=self.prefix + b64_key)

            new_value = self._encode(str(int(self._decode(node.value)) + num))

            try:

                node = self.client.test_and_set(

                    key=node.key, value=new_value, prev_value=node.value

                )

                return int(self._decode(node.value))

            except etcd.EtcdCompareFailed:

                cas_delay()



    def wait(self, keys, override_timeout: Optional[datetime.timedelta] = None):

        

        b64_keys = [self.prefix + self._encode(key) for key in keys]

        kvs = self._try_wait_get(b64_keys, override_timeout)

        if kvs is None:

            raise LookupError("Timeout while waiting for keys in EtcdStore")

                                    



    def check(self, keys) -> bool:

        

        b64_keys = [self.prefix + self._encode(key) for key in keys]

        kvs = self._try_wait_get(

            b64_keys,

            override_timeout=datetime.timedelta(microseconds=1),                 

        )

        return kvs is not None



     

                                                                            

                                                  

                                                  

     

    def _encode(self, value) -> str:

        if type(value) == bytes:

            return b64encode(value).decode()

        elif type(value) == str:

            return b64encode(value.encode()).decode()

        raise ValueError("Value must be of type str or bytes")



     

                                                        

                                                                                

     

    def _decode(self, value) -> bytes:

        if type(value) == bytes:

            return b64decode(value)

        elif type(value) == str:

            return b64decode(value.encode())

        raise ValueError("Value must be of type str or bytes")



     

                                                                                   

                                      

                                                               

     

                                                                       

                                   

     

    def _try_wait_get(self, b64_keys, override_timeout=None):

        timeout = self.timeout if override_timeout is None else override_timeout                              

        deadline = time.time() + timeout.total_seconds()



        while True:

                                                                             

            all_nodes = None

            try:

                all_nodes = self.client.get(key=self.prefix)

                req_nodes = {

                    node.key: node.value

                    for node in all_nodes.children

                    if node.key in b64_keys

                }



                if len(req_nodes) == len(b64_keys):

                                            

                    return req_nodes

            except etcd.EtcdKeyNotFound:

                pass



            watch_timeout = deadline - time.time()

            if watch_timeout <= 0:

                return None



            try:

                index = all_nodes.etcd_index + 1 if all_nodes else 0

                self.client.watch(

                    key=self.prefix,

                    recursive=True,

                    timeout=watch_timeout,

                    index=index,

                )

            except etcd.EtcdWatchTimedOut:

                if time.time() >= deadline:

                    return None

                else:

                    continue

            except etcd.EtcdEventIndexCleared:

                continue

