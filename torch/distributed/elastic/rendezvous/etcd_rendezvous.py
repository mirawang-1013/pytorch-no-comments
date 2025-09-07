                      

                          



                                                  

                      

 

                                                                       

                                                         



import json

import logging

import sys

import threading

import time

from typing import Optional





try:

    import etcd                        

except ModuleNotFoundError:

    from . import _etcd_stub as etcd



from torch.distributed.elastic.rendezvous import (

    RendezvousClosedError,

    RendezvousError,

    RendezvousHandler,

    RendezvousInfo,

    RendezvousParameters,

    RendezvousStoreInfo,

    RendezvousTimeoutError,

)



from .etcd_store import cas_delay, EtcdStore

from .utils import parse_rendezvous_endpoint





__all__ = [

    "EtcdRendezvousRetryableFailure",

    "EtcdRendezvousRetryImmediately",

    "EtcdRendezvousHandler",

    "EtcdRendezvous",

    "create_rdzv_handler",

]



_log_fmt = logging.Formatter("%(levelname)s %(asctime)s %(message)s")

_log_handler = logging.StreamHandler(sys.stderr)

_log_handler.setFormatter(_log_fmt)



logger = logging.getLogger(__name__)

logger.propagate = False

logger.setLevel(logging.INFO)

logger.addHandler(_log_handler)





                                                                

                                                                

                                            

                                                      

class EtcdRendezvousRetryableFailure(Exception):

    pass





                                                                         

                                                                 

class EtcdRendezvousRetryImmediately(Exception):

    pass





                                     

_DEFAULT_TIMEOUT: int = 600              



                                                                    

                                                 

_DEFAULT_LAST_CALL_TIMEOUT: int = 30              



                                                     

CONST_ETCD_SETUP_TTL = 5

CONST_ETCD_FROZEN_TTL = 10

CONST_ETCD_JOINABLE_EPHEMERAL_TTL = 10



                                                 

CONST_WORKER_KEEPALIVE_TTL = 10



                                                                            

                                                                     

                                                                               

                                                                             

                                                                        

CONST_RUNID_SUBROOT_TTL = 7200           





class EtcdRendezvousHandler(RendezvousHandler):

    



    def __init__(self, rdzv_impl: "EtcdRendezvous", local_addr: Optional[str]):

        



        self._rdzv_impl = rdzv_impl

        self._local_addr = local_addr



    def __del__(self):

                                                     

        del self._rdzv_impl



    def get_backend(self) -> str:

        return "etcd"



    def next_rendezvous(self):

        rdzv_version, rank, world_size = self._rdzv_impl.rendezvous_barrier()



        logger.info("Creating EtcdStore as the c10d::Store implementation")

        store = self._rdzv_impl.setup_kv_store(rdzv_version)



        bootstrap_store_info = RendezvousStoreInfo.build(

            rank, store, local_addr=self._local_addr

        )

        return RendezvousInfo(store, rank, world_size, bootstrap_store_info)



    def is_closed(self):

        try:

            _, state = self._rdzv_impl.get_rdzv_state()

            return state["status"] == "closed"

        except etcd.EtcdKeyNotFound:

                                                          

            return False



    def set_closed(self):

        self._rdzv_impl.set_closed()



    def num_nodes_waiting(self):

        try:

            _, state = self._rdzv_impl.get_rdzv_state()

            if state["status"] == "final":

                return state["num_workers_waiting"]

        except etcd.EtcdKeyNotFound:

            pass

        return 0



    def get_run_id(self) -> str:

        return self._rdzv_impl._run_id



    def shutdown(self) -> bool:

        try:

            self.set_closed()

            return True

        except BaseException as e:              

            logger.warning("Shutdown failed. Error occurred: %s", str(e))

            return False





                                                          

                                                                     

                                                                        

                                                                      

                                   

 

class EtcdRendezvous:

    



    def __init__(

        self,

        client,

        prefix,

        run_id,

        num_min_workers,

        num_max_workers,

        timeout,

        last_call_timeout,

    ):

        self.client = client

        logger.info("Etcd machines: %s", self.client.machines)



        self._prefix = prefix

        self._run_id = run_id

        self._num_min_workers = num_min_workers

        self._num_max_workers = num_max_workers

        self._timeout = timeout

        self._last_call_timeout = last_call_timeout



                                                                    

        self._lease_run_id_stop = None

        self._lease_this_rank_stop = None



        if not self._prefix.endswith("/"):

            self._prefix += "/"



                                                       

        if self._prefix != "/":

            self.create_path_if_not_exists(self._prefix)



                                                                        

        self.create_path_if_not_exists(self.get_path(""), ttl=CONST_RUNID_SUBROOT_TTL)

        self._lease_run_id_stop = self.setup_lease_renewal(

            self.get_path(""), ttl=CONST_RUNID_SUBROOT_TTL

        )



                                        

        self.create_path_if_not_exists(self.get_path("/rdzv"))



                                                               

        try:

            self.client.write(

                key=self.get_path("/rdzv/version_counter"), value="0", prevExist=False

            )

        except etcd.EtcdAlreadyExist:

            pass



    def __del__(self):

                                                     

        if self._lease_run_id_stop is not None:

            self._lease_run_id_stop.set()



        if self._lease_this_rank_stop is not None:

            self._lease_this_rank_stop.set()



    def rendezvous_barrier(self):

        

        self._rendezvous_deadline = time.time() + self._timeout

        while True:

            if time.time() > self._rendezvous_deadline:

                raise RendezvousTimeoutError



            logger.info("Attempting to join next rendezvous")

            try:

                                                                         

                if self._lease_this_rank_stop is not None:

                    self._lease_this_rank_stop.set()



                return self.init_phase()



            except EtcdRendezvousRetryImmediately:

                                                                         

                pass



            except EtcdRendezvousRetryableFailure:

                                                                  

                                        

                time.sleep(1)



            except RendezvousTimeoutError:

                logger.info("Rendezvous timeout occurred in EtcdRendezvousHandler")

                raise



            except RendezvousClosedError:

                logger.info(

                    "Rendezvous for run_id=%s was observed to be closed", self._run_id

                )

                raise



            except RendezvousError:

                raise



            except Exception as e:

                                                                    

                                        

                                                                         

                                                                                    

                logger.info("Rendezvous attempt failed, will retry. Reason: %s", e)

                time.sleep(1)



    def init_phase(self):

        

        try:

            active_version = self.try_create_rendezvous()

            state = json.loads(active_version.value)

            logger.info("New rendezvous state created: %s", state)

        except etcd.EtcdAlreadyExist:

            active_version, state = self.get_rdzv_state()

                                                                                  

                                                                              

            logger.info("Observed existing rendezvous state: %s", state)



        if state["status"] == "closed":

            raise RendezvousClosedError



        if state["status"] == "joinable":

            return self.join_phase(state["version"])



        if state["status"] == "final":

            self.handle_existing_rendezvous(state["version"])

            raise EtcdRendezvousRetryImmediately



        self.try_wait_for_state_change(etcd_index=active_version.etcd_index + 1)

        raise EtcdRendezvousRetryableFailure



    def join_phase(self, expected_version):

        

                                                                          

        active_version, this_rank = self.join_rendezvous(expected_version)

        state = json.loads(active_version.value)

        logger.info(

            "Joined rendezvous version %s as rank %s. Full state: %s",

            state["version"],

            this_rank,

            state,

        )



                                                                        

                                                                     

                                                                              

                                                                             

                     

                                                                            

                                                                    

                                          



        if this_rank == self._num_min_workers - 1 and state["status"] == "joinable":

            logger.info("Rank %s is responsible for join last call.", this_rank)

            last_call_deadline = time.time() + self._last_call_timeout

            self.handle_join_last_call(expected_version, last_call_deadline)

            logger.info("Rank %s finished join last call.", this_rank)



                                                                                  

        logger.info("Waiting for remaining peers.")

        active_version = self.wait_for_peers(expected_version)

        state = json.loads(active_version.value)



        assert state["version"] == expected_version, (

            "Logic error: failed to observe version mismatch"

        )



        return self.confirm_phase(expected_version, this_rank)



    def confirm_phase(self, expected_version, this_rank):

        

        logger.info("All peers arrived. Confirming membership.")

        self.confirm_membership(expected_version, this_rank)



        logger.info("Waiting for confirmations from all peers.")

        active_version = self.wait_for_final(expected_version)

        state = json.loads(active_version.value)



        logger.info(

            "Rendezvous version %s is complete. Final state: %s",

            state["version"],

            state,

        )



                                                               

        return state["version"], this_rank, len(state["participants"])



    def handle_existing_rendezvous(self, expected_version):

        

                                                              

                                      

                                                             

                                                                   

        active_state = self.announce_self_waiting(expected_version)

        logger.info(

            "Added self to waiting list. Rendezvous full state: %s", active_state.value

        )



        self.wait_for_rendezvous_to_free(expected_version)

        logger.info(

            "Previously existing rendezvous state changed. Will re-try joining."

        )



    def try_create_rendezvous(self):

        

                                                                       

                                                                        

                                                    

        active_version = self.client.write(

            key=self.get_path("/rdzv/active_version"),

            value=json.dumps({"status": "setup"}),

            prevExist=False,

            ttl=CONST_ETCD_SETUP_TTL,

        )



        try:

            version_counter = self.client.get(self.get_path("/rdzv/version_counter"))

            version_counter.value = str(int(version_counter.value) + 1)

            self.client.update(version_counter)

        except (etcd.EtcdKeyNotFound, etcd.EtcdCompareFailed) as e:

            raise RendezvousError(

                "Unexpected state of EtcdRendezvousHandler, worker needs to die."

            ) from e



                                                                                

                                                                             

                                   



                                                    

        self.client.write(

            key=self.get_path(f"/rdzv/v_{version_counter.value}"),

            value=None,

            dir=True,

            prevExist=False,

        )



                                                                         

                                                                             

                                                     

        return self.client.test_and_set(

            key=self.get_path("/rdzv/active_version"),

            value=json.dumps(

                {

                    "status": "joinable",

                    "version": version_counter.value,

                    "participants": [],

                }

            ),

            prev_value=active_version.value,

        )



    def join_rendezvous(self, expected_version):

        

                                                               

        while True:

            cas_delay()

            active_version, state = self.get_rdzv_state()



            if state["status"] != "joinable":

                raise EtcdRendezvousRetryableFailure(

                    "Rendezvous state became non-joinable before we could join. "

                    "Must join next one."

                )



            if state["version"] != expected_version:

                raise EtcdRendezvousRetryImmediately(

                    "Rendezvous version changed. Must try join the new one."

                )



            assert len(state["participants"]) < self._num_max_workers, (

                "Logic error: joinable rendezvous should always have space left"

            )



            this_rank = len(state["participants"])

            state["participants"].append(this_rank)



                                                                               

                                                      

            set_ttl: Optional[int] = None

            if len(state["participants"]) == self._num_max_workers:

                state["status"] = "frozen"

                state["keep_alives"] = []

                set_ttl = CONST_ETCD_FROZEN_TTL

            elif len(state["participants"]) >= self._num_min_workers:

                set_ttl = CONST_ETCD_JOINABLE_EPHEMERAL_TTL



            try:

                                   

                active_version = self.client.test_and_set(

                    key=self.get_path("/rdzv/active_version"),

                    value=json.dumps(state),

                    prev_value=active_version.value,

                    ttl=set_ttl,

                )

                                       

                return active_version, this_rank



            except etcd.EtcdCompareFailed:

                logger.info("Join rendezvous CAS unsuccessful, retrying")



    def wait_for_peers(self, expected_version):

        

        active_version, state = self.get_rdzv_state()

        while True:

            if state["status"] == "frozen" and state["version"] == expected_version:

                                             

                return active_version



            elif state["status"] == "joinable" and state["version"] == expected_version:

                                                              

                active_version, state = self.try_wait_for_state_change(

                    etcd_index=active_version.etcd_index + 1

                )



            else:

                                                            

                raise EtcdRendezvousRetryableFailure(

                    "Rendezvous state transition no longer possible. Must re-enter."

                )



    def confirm_membership(self, expected_version, this_rank):

        

                               

        while True:

            cas_delay()

            active_version, state = self.get_rdzv_state()



            if state["status"] != "frozen":

                raise EtcdRendezvousRetryImmediately(

                    "Rendezvous no longer frozen, before we confirmed. "

                    "Must join next one"

                )

            if state["version"] != expected_version:

                raise EtcdRendezvousRetryImmediately(

                    "Rendezvous version changed. Must try join the new one."

                )



            this_lease_key = self.get_path(

                f"/rdzv/v_{expected_version}/rank_{this_rank}"

            )

            self.client.set(this_lease_key, value=None, ttl=CONST_WORKER_KEEPALIVE_TTL)



            state["keep_alives"].append(this_lease_key)

            if len(state["keep_alives"]) == len(state["participants"]):

                                                                 

                state["status"] = "final"

                state["num_workers_waiting"] = 0

                finalize = True

            else:

                finalize = False



            try:

                                                                                    

                active_version = self.client.test_and_set(

                    key=self.get_path("/rdzv/active_version"),

                    value=json.dumps(state),

                    prev_value=active_version.value,

                    ttl=None if finalize else CONST_ETCD_FROZEN_TTL,

                )



                self._lease_this_rank_stop = self.setup_lease_renewal(

                    this_lease_key, ttl=CONST_WORKER_KEEPALIVE_TTL

                )

                return active_version



            except etcd.EtcdCompareFailed:

                logger.info("Confirm membership CAS unsuccessful, retrying")



    def wait_for_final(self, expected_version):

        

        active_version, state = self.get_rdzv_state()

        while True:

            if state["status"] == "final" and state["version"] == expected_version:

                                                                      

                return active_version



            elif state["status"] == "frozen" and state["version"] == expected_version:

                                                              

                active_version, state = self.try_wait_for_state_change(

                    etcd_index=active_version.etcd_index + 1

                )



            else:

                                                            

                raise EtcdRendezvousRetryableFailure(

                    "Rendezvous state transition no longer possible. Must re-enter."

                )



    def announce_self_waiting(self, expected_version):

        

        while True:

            cas_delay()

            active_version, state = self.get_rdzv_state()



            if state["status"] != "final" or state["version"] != expected_version:

                raise EtcdRendezvousRetryImmediately



                                                                       

            state["num_workers_waiting"] += 1



            try:

                active_version = self.client.test_and_set(

                    key=self.get_path("/rdzv/active_version"),

                    value=json.dumps(state),

                    prev_value=active_version.value,

                )

                return active_version



            except etcd.EtcdCompareFailed:

                logger.info("Announce self as waiting CAS unsuccessful, retrying")



    def wait_for_rendezvous_to_free(self, expected_version):

        

        active_version, state = self.get_rdzv_state()

        while True:

            if state["status"] != "final" or state["version"] != expected_version:

                return



                                                                               

                                                           

                                                                               

            alive_members = self.client.get(

                self.get_path(f"/rdzv/v_{expected_version}")

            )

            keep_alive_keys = [ch.key for ch in alive_members.children]



            for key in state["keep_alives"]:

                if key not in keep_alive_keys:

                                                                                   

                                                                                

                    logger.info("Keep-alive key %s is not renewed.", key)

                    logger.info(

                        "Rendezvous version %s is incomplete. ", expected_version

                    )

                    logger.info("Attempting to destroy it.")



                                                                             

                                                                                     

                                                             

                    self.client.delete(

                        key=self.get_path("/rdzv/active_version"),

                        prevValue=active_version.value,

                    )



                    logger.info(

                        "Destroyed rendezvous version %s successfully.",

                        expected_version,

                    )



                                                           

                    return



                                                                       

                                                                        

            try:

                overall_timeout = (

                    max(self._rendezvous_deadline - time.time(), 0.0) + 1.0

                )

                self.client.watch(

                    key=self.get_path("/rdzv"),

                    index=active_version.etcd_index + 1,

                    recursive=True,

                    timeout=overall_timeout,

                )

            except (etcd.EtcdEventIndexCleared, etcd.EtcdWatchTimedOut):

                pass



            if time.time() > self._rendezvous_deadline:

                raise RendezvousTimeoutError

            active_version, state = self.get_rdzv_state()



    def handle_join_last_call(self, expected_version, deadline):

        

        active_version, state = self.get_rdzv_state()

        while True:

            if state["status"] == "frozen" and state["version"] == expected_version:

                                                                                     

                                                                     

                return



            if state["status"] != "joinable" or state["version"] != expected_version:

                raise EtcdRendezvousRetryableFailure(

                    "Rendezvous state transition no longer possible. Must re-enter."

                )



                                                                                  

            if time.time() >= deadline:

                state["status"] = "frozen"

                state["keep_alives"] = []

                try:

                    active_version = self.client.test_and_set(

                        key=self.get_path("/rdzv/active_version"),

                        value=json.dumps(state),

                        prev_value=active_version.value,

                        ttl=CONST_ETCD_FROZEN_TTL,

                    )

                                                                  

                    return

                except etcd.EtcdCompareFailed:

                    logger.info(

                        "Join last-call transition CAS unsuccessful. Will retry"

                    )

                    cas_delay()

                    active_version, state = self.get_rdzv_state()

                    continue



                                                                         

                                                                        

                                                                      

                                                          

            try:

                active_version = self.client.test_and_set(

                    key=self.get_path("/rdzv/active_version"),

                    value=active_version.value,

                    prev_value=active_version.value,

                    ttl=CONST_ETCD_JOINABLE_EPHEMERAL_TTL,

                )



                                          

                timeout = min(

                    CONST_ETCD_JOINABLE_EPHEMERAL_TTL / 2,

                    deadline - time.time() + 1.0,                             

                )

                active_version, state = self.try_wait_for_state_change(

                    etcd_index=active_version.etcd_index + 1, timeout=timeout

                )

            except etcd.EtcdCompareFailed:

                logger.info("Join last-call TTL refresh CAS unsuccessful, will retry")

                cas_delay()

                active_version, state = self.get_rdzv_state()



    def set_closed(self):

        

        while True:

            active_version, state = self.get_rdzv_state()



            if state["status"] == "closed":

                                                 

                return



            state["status"] = "closed"

            try:

                self.client.test_and_set(

                    key=self.get_path("/rdzv/active_version"),

                    value=json.dumps(state),

                    prev_value=active_version.value,

                )

                return



            except etcd.EtcdCompareFailed:

                logger.info("Set closed CAS unsuccessful, retrying")

                cas_delay()



    def get_rdzv_state(self):

        active_version = self.client.get(key=self.get_path("/rdzv/active_version"))

        return active_version, json.loads(active_version.value)



    def try_wait_for_state_change(self, etcd_index, timeout=None):

                                                                          

        overall_timeout = max(self._rendezvous_deadline - time.time(), 0.0) + 1.0

        timeout = overall_timeout if timeout is None else min(timeout, overall_timeout)



        try:

            self.client.watch(

                self.get_path("/rdzv/active_version"), index=etcd_index, timeout=timeout

            )

        except (etcd.EtcdEventIndexCleared, etcd.EtcdWatchTimedOut):

            pass



        if time.time() > self._rendezvous_deadline:

            raise RendezvousTimeoutError



                                                                                     

        return self.get_rdzv_state()



    def get_path(self, path):

        if not path.startswith("/"):

            path = "/" + path



        return f"{self._prefix}run_{self._run_id}{path}"



    def create_path_if_not_exists(self, full_path, ttl=None):

        try:

            self.client.write(

                key=full_path, value=None, dir=True, prevExist=False, ttl=ttl

            )

        except etcd.EtcdAlreadyExist:

            pass



    def setup_lease_renewal(self, full_path, ttl):

                                                                         

                                                                        

                                                                            

                                                                        

                                            

        def lease_worker(client, path, ttl, stop_event):

            while True:

                try:

                    client.refresh(path, ttl=ttl)

                except etcd.EtcdKeyNotFound:

                    break

                except ConnectionRefusedError:

                                                                                                          

                                                                                       

                    break



                if stop_event.wait(timeout=ttl / 2):

                    break



        lease_stop_event = threading.Event()

        lease_thread = threading.Thread(

            target=lease_worker, args=(self.client, full_path, ttl, lease_stop_event)

        )



        lease_thread.daemon = True

        lease_thread.start()



        return lease_stop_event



    def store_extra_data(self, rdzv_version, key, value):

        node = self.get_path(f"/rdzv/v_{rdzv_version}/extra_data")

        try:

                                                    

            extra_data = self.client.write(

                key=node, value=json.dumps({key: value}), prevExist=False

            )

            return

        except etcd.EtcdAlreadyExist:

            pass



                                                                 

        while True:

                                                                                            

            extra_data = self.client.get(node)



            new_extra_data_value = json.loads(extra_data.value)

            new_extra_data_value[key] = value



            try:

                extra_data = self.client.test_and_set(

                    key=node,

                    value=json.dumps(new_extra_data_value),

                    prev_value=extra_data.value,

                )

                return

            except etcd.EtcdCompareFailed:

                logger.info("Store extra_data CAS unsuccessful, retrying")

                time.sleep(0.1)



    def load_extra_data(self, rdzv_version, key, timeout=None):

                                                                       

        node = self.get_path(f"/rdzv/v_{rdzv_version}/extra_data")

        node_dir = self.get_path(f"/rdzv/v_{rdzv_version}")



                                 

                                                      

        while True:

                                                                       

            root = self.client.get(node_dir)



                                                    

            extra_data = [n for n in root.children if n.key == node]

            assert len(extra_data) <= 1



                                                                          

            if len(extra_data) == 1:

                extra_data_dict = json.loads(extra_data[0].value)

                if key in extra_data_dict:

                    return extra_data_dict[key]



                                                                                   

                                                                           

            try:

                self.client.watch(node, index=root.etcd_index + 1)

            except (etcd.EtcdEventIndexCleared, etcd.EtcdWatchTimedOut):

                pass



    def setup_kv_store(self, rdzv_version):

        store_path = self.get_path(f"/rdzv/v_{rdzv_version}/kv")

        self.create_path_if_not_exists(store_path)

        return EtcdStore(etcd_client=self.client, etcd_store_prefix=store_path)





def _create_etcd_client(params: RendezvousParameters) -> etcd.Client:

    

    hostname, port = parse_rendezvous_endpoint(params.endpoint, 2379)



                                

    protocol = params.config.get("protocol")

    if protocol is None:

        protocol = "http"

    else:

        if protocol != "http" and protocol != "https":

            raise ValueError("The etcd protocol must be HTTP or HTTPS.")



                                

    ssl_cert = params.config.get("cert")

    if ssl_cert is not None:

        cert_key = params.config.get("key")

        if cert_key is not None:

                                                                               

                                  

            ssl_cert = (ssl_cert, cert_key)



                          

    ca_cert = params.config.get("cacert")



    return etcd.Client(

        hostname,

        port,

        protocol=protocol,

        cert=ssl_cert,

        ca_cert=ca_cert,

        allow_reconnect=True,

    )





                                                     

def create_rdzv_handler(params: RendezvousParameters) -> RendezvousHandler:

    

    client = _create_etcd_client(params)



    etcd_prefix = params.get("etcd_prefix", "/torchelastic/p2p")



    rdzv = EtcdRendezvous(

        client=client,

        prefix=etcd_prefix,

        run_id=params.run_id,

        num_min_workers=params.min_nodes,

        num_max_workers=params.max_nodes,

        timeout=params.get_as_int("timeout", _DEFAULT_TIMEOUT),

        last_call_timeout=params.get_as_int(

            "last_call_timeout", _DEFAULT_LAST_CALL_TIMEOUT

        ),

    )

    return EtcdRendezvousHandler(

        rdzv_impl=rdzv,

        local_addr=params.local_addr,

    )

