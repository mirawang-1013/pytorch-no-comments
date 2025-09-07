                          

"""Provide an API for writing protocol buffers to event files to be consumed by TensorBoard for visualization."""



import os

import time

from typing import Optional, TYPE_CHECKING, Union



import torch



if TYPE_CHECKING:

    from matplotlib.figure import Figure

from tensorboard.compat import tf

from tensorboard.compat.proto import event_pb2

from tensorboard.compat.proto.event_pb2 import Event, SessionLog

from tensorboard.plugins.projector.projector_config_pb2 import ProjectorConfig

from tensorboard.summary.writer.event_file_writer import EventFileWriter



from ._convert_np import make_np

from ._embedding import get_embedding_info, make_mat, make_sprite, make_tsv, write_pbtxt

from ._onnx_graph import load_onnx_graph

from ._pytorch_graph import graph

from ._utils import figure_to_image

from .summary import (

    audio,

    custom_scalars,

    histogram,

    histogram_raw,

    hparams,

    image,

    image_boxes,

    mesh,

    pr_curve,

    pr_curve_raw,

    scalar,

    tensor_proto,

    text,

    video,

)



__all__ = ["FileWriter", "SummaryWriter"]





class FileWriter:

    



    def __init__(self, log_dir, max_queue=10, flush_secs=120, filename_suffix=""):

        

                                                                      

                               

                                                                 

                                                  

        log_dir = str(log_dir)

        self.event_writer = EventFileWriter(

            log_dir, max_queue, flush_secs, filename_suffix

        )



    def get_logdir(self):

        

        return self.event_writer.get_logdir()



    def add_event(self, event, step=None, walltime=None):

        

        event.wall_time = time.time() if walltime is None else walltime

        if step is not None:

                                                                     

                                                                   

            event.step = int(step)

        self.event_writer.add_event(event)



    def add_summary(self, summary, global_step=None, walltime=None):

        

        event = event_pb2.Event(summary=summary)

        self.add_event(event, global_step, walltime)



    def add_graph(self, graph_profile, walltime=None):

        

        graph = graph_profile[0]

        stepstats = graph_profile[1]

        event = event_pb2.Event(graph_def=graph.SerializeToString())

        self.add_event(event, None, walltime)



        trm = event_pb2.TaggedRunMetadata(

            tag="step1", run_metadata=stepstats.SerializeToString()

        )

        event = event_pb2.Event(tagged_run_metadata=trm)

        self.add_event(event, None, walltime)



    def add_onnx_graph(self, graph, walltime=None):

        

        event = event_pb2.Event(graph_def=graph.SerializeToString())

        self.add_event(event, None, walltime)



    def flush(self):

        

        self.event_writer.flush()



    def close(self):

        

        self.event_writer.close()



    def reopen(self):

        

        self.event_writer.reopen()





class SummaryWriter:

    



    def __init__(

        self,

        log_dir=None,

        comment="",

        purge_step=None,

        max_queue=10,

        flush_secs=120,

        filename_suffix="",

    ):

        

        torch._C._log_api_usage_once("tensorboard.create.summarywriter")

        if not log_dir:

            import socket

            from datetime import datetime



            current_time = datetime.now().strftime("%b%d_%H-%M-%S")

            log_dir = os.path.join(

                "runs", current_time + "_" + socket.gethostname() + comment

            )

        self.log_dir = log_dir

        self.purge_step = purge_step

        self.max_queue = max_queue

        self.flush_secs = flush_secs

        self.filename_suffix = filename_suffix



                                                                           

                                        

        self.file_writer = self.all_writers = None

        self._get_file_writer()



                                                                                                

        v = 1e-12

        buckets = []

        neg_buckets = []

        while v < 1e20:

            buckets.append(v)

            neg_buckets.append(-v)

            v *= 1.1

        self.default_bins = neg_buckets[::-1] + [0] + buckets



    def _get_file_writer(self):

        

        if self.all_writers is None or self.file_writer is None:

            self.file_writer = FileWriter(

                self.log_dir, self.max_queue, self.flush_secs, self.filename_suffix

            )

            self.all_writers = {self.file_writer.get_logdir(): self.file_writer}

            if self.purge_step is not None:

                most_recent_step = self.purge_step

                self.file_writer.add_event(

                    Event(step=most_recent_step, file_version="brain.Event:2")

                )

                self.file_writer.add_event(

                    Event(

                        step=most_recent_step,

                        session_log=SessionLog(status=SessionLog.START),

                    )

                )

                self.purge_step = None

        return self.file_writer



    def get_logdir(self):

        

        return self.log_dir



    def add_hparams(

        self,

        hparam_dict,

        metric_dict,

        hparam_domain_discrete=None,

        run_name=None,

        global_step=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_hparams")

        if type(hparam_dict) is not dict or type(metric_dict) is not dict:

            raise TypeError("hparam_dict and metric_dict should be dictionary.")

        exp, ssi, sei = hparams(hparam_dict, metric_dict, hparam_domain_discrete)



        if not run_name:

            run_name = str(time.time())

        logdir = os.path.join(self._get_file_writer().get_logdir(), run_name)

        with SummaryWriter(log_dir=logdir) as w_hp:

            w_hp.file_writer.add_summary(exp, global_step)

            w_hp.file_writer.add_summary(ssi, global_step)

            w_hp.file_writer.add_summary(sei, global_step)

            for k, v in metric_dict.items():

                w_hp.add_scalar(k, v, global_step)



    def add_scalar(

        self,

        tag,

        scalar_value,

        global_step=None,

        walltime=None,

        new_style=False,

        double_precision=False,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_scalar")



        summary = scalar(

            tag, scalar_value, new_style=new_style, double_precision=double_precision

        )

        self._get_file_writer().add_summary(summary, global_step, walltime)



    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, walltime=None):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_scalars")

        walltime = time.time() if walltime is None else walltime

        fw_logdir = self._get_file_writer().get_logdir()

        for tag, scalar_value in tag_scalar_dict.items():

            fw_tag = fw_logdir + "/" + main_tag.replace("/", "_") + "_" + tag

            assert self.all_writers is not None

            if fw_tag in self.all_writers.keys():

                fw = self.all_writers[fw_tag]

            else:

                fw = FileWriter(

                    fw_tag, self.max_queue, self.flush_secs, self.filename_suffix

                )

                self.all_writers[fw_tag] = fw

            fw.add_summary(scalar(main_tag, scalar_value), global_step, walltime)



    def add_tensor(

        self,

        tag,

        tensor,

        global_step=None,

        walltime=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_tensor")



        summary = tensor_proto(tag, tensor)

        self._get_file_writer().add_summary(summary, global_step, walltime)



    def add_histogram(

        self,

        tag,

        values,

        global_step=None,

        bins="tensorflow",

        walltime=None,

        max_bins=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_histogram")

        if isinstance(bins, str) and bins == "tensorflow":

            bins = self.default_bins

        self._get_file_writer().add_summary(

            histogram(tag, values, bins, max_bins=max_bins), global_step, walltime

        )



    def add_histogram_raw(

        self,

        tag,

        min,

        max,

        num,

        sum,

        sum_squares,

        bucket_limits,

        bucket_counts,

        global_step=None,

        walltime=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_histogram_raw")

        if len(bucket_limits) != len(bucket_counts):

            raise ValueError(

                "len(bucket_limits) != len(bucket_counts), see the document."

            )

        self._get_file_writer().add_summary(

            histogram_raw(

                tag, min, max, num, sum, sum_squares, bucket_limits, bucket_counts

            ),

            global_step,

            walltime,

        )



    def add_image(

        self, tag, img_tensor, global_step=None, walltime=None, dataformats="CHW"

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_image")

        self._get_file_writer().add_summary(

            image(tag, img_tensor, dataformats=dataformats), global_step, walltime

        )



    def add_images(

        self, tag, img_tensor, global_step=None, walltime=None, dataformats="NCHW"

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_images")

        self._get_file_writer().add_summary(

            image(tag, img_tensor, dataformats=dataformats), global_step, walltime

        )



    def add_image_with_boxes(

        self,

        tag,

        img_tensor,

        box_tensor,

        global_step=None,

        walltime=None,

        rescale=1,

        dataformats="CHW",

        labels=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_image_with_boxes")

        if labels is not None:

            if isinstance(labels, str):

                labels = [labels]

            if len(labels) != box_tensor.shape[0]:

                labels = None

        self._get_file_writer().add_summary(

            image_boxes(

                tag,

                img_tensor,

                box_tensor,

                rescale=rescale,

                dataformats=dataformats,

                labels=labels,

            ),

            global_step,

            walltime,

        )



    def add_figure(

        self,

        tag: str,

        figure: Union["Figure", list["Figure"]],

        global_step: Optional[int] = None,

        close: bool = True,

        walltime: Optional[float] = None,

    ) -> None:

        

        torch._C._log_api_usage_once("tensorboard.logging.add_figure")

        if isinstance(figure, list):

            self.add_image(

                tag,

                figure_to_image(figure, close),

                global_step,

                walltime,

                dataformats="NCHW",

            )

        else:

            self.add_image(

                tag,

                figure_to_image(figure, close),

                global_step,

                walltime,

                dataformats="CHW",

            )



    def add_video(self, tag, vid_tensor, global_step=None, fps=4, walltime=None):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_video")

        self._get_file_writer().add_summary(

            video(tag, vid_tensor, fps), global_step, walltime

        )



    def add_audio(

        self, tag, snd_tensor, global_step=None, sample_rate=44100, walltime=None

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_audio")

        self._get_file_writer().add_summary(

            audio(tag, snd_tensor, sample_rate=sample_rate), global_step, walltime

        )



    def add_text(self, tag, text_string, global_step=None, walltime=None):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_text")

        self._get_file_writer().add_summary(

            text(tag, text_string), global_step, walltime

        )



    def add_onnx_graph(self, prototxt):

        torch._C._log_api_usage_once("tensorboard.logging.add_onnx_graph")

        self._get_file_writer().add_onnx_graph(load_onnx_graph(prototxt))



    def add_graph(

        self, model, input_to_model=None, verbose=False, use_strict_trace=True

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_graph")

                                                              

        self._get_file_writer().add_graph(

            graph(model, input_to_model, verbose, use_strict_trace)

        )



    @staticmethod

    def _encode(rawstr):

                                                                                            

        retval = rawstr

        retval = retval.replace("%", f"%{ord('%'):02x}")

        retval = retval.replace("/", f"%{ord('/'):02x}")

        retval = retval.replace("\\", "%%%02x" % (ord("\\")))               

        return retval



    def add_embedding(

        self,

        mat,

        metadata=None,

        label_img=None,

        global_step=None,

        tag="default",

        metadata_header=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_embedding")

        mat = make_np(mat)

        if global_step is None:

            global_step = 0

                          



                                                                     

                                                                         

        subdir = f"{str(global_step).zfill(5)}/{self._encode(tag)}"

        save_path = os.path.join(self._get_file_writer().get_logdir(), subdir)



        fs = tf.io.gfile

        if fs.exists(save_path):

            if fs.isdir(save_path):

                print(

                    "warning: Embedding dir exists, did you set global_step for add_embedding()?"

                )

            else:

                raise NotADirectoryError(

                    f"Path: `{save_path}` exists, but is a file. Cannot proceed."

                )

        else:

            fs.makedirs(save_path)



        if metadata is not None:

            assert mat.shape[0] == len(

                metadata

            ), "#labels should equal with #data points"

            make_tsv(metadata, save_path, metadata_header=metadata_header)



        if label_img is not None:

            assert (

                mat.shape[0] == label_img.shape[0]

            ), "#images should equal with #data points"

            make_sprite(label_img, save_path)



        assert (

            mat.ndim == 2

        ), "mat should be 2D, where mat.size(0) is the number of data points"

        make_mat(mat, save_path)



                                                                              

                                                                         

                            

        if not hasattr(self, "_projector_config"):

            self._projector_config = ProjectorConfig()

        embedding_info = get_embedding_info(

            metadata, label_img, subdir, global_step, tag

        )

        self._projector_config.embeddings.extend([embedding_info])



        from google.protobuf import text_format



        config_pbtxt = text_format.MessageToString(self._projector_config)

        write_pbtxt(self._get_file_writer().get_logdir(), config_pbtxt)



    def add_pr_curve(

        self,

        tag,

        labels,

        predictions,

        global_step=None,

        num_thresholds=127,

        weights=None,

        walltime=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_pr_curve")

        labels, predictions = make_np(labels), make_np(predictions)

        self._get_file_writer().add_summary(

            pr_curve(tag, labels, predictions, num_thresholds, weights),

            global_step,

            walltime,

        )



    def add_pr_curve_raw(

        self,

        tag,

        true_positive_counts,

        false_positive_counts,

        true_negative_counts,

        false_negative_counts,

        precision,

        recall,

        global_step=None,

        num_thresholds=127,

        weights=None,

        walltime=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_pr_curve_raw")

        self._get_file_writer().add_summary(

            pr_curve_raw(

                tag,

                true_positive_counts,

                false_positive_counts,

                true_negative_counts,

                false_negative_counts,

                precision,

                recall,

                num_thresholds,

                weights,

            ),

            global_step,

            walltime,

        )



    def add_custom_scalars_multilinechart(

        self, tags, category="default", title="untitled"

    ):

        

        torch._C._log_api_usage_once(

            "tensorboard.logging.add_custom_scalars_multilinechart"

        )

        layout = {category: {title: ["Multiline", tags]}}

        self._get_file_writer().add_summary(custom_scalars(layout))



    def add_custom_scalars_marginchart(

        self, tags, category="default", title="untitled"

    ):

        

        torch._C._log_api_usage_once(

            "tensorboard.logging.add_custom_scalars_marginchart"

        )

        assert len(tags) == 3

        layout = {category: {title: ["Margin", tags]}}

        self._get_file_writer().add_summary(custom_scalars(layout))



    def add_custom_scalars(self, layout):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_custom_scalars")

        self._get_file_writer().add_summary(custom_scalars(layout))



    def add_mesh(

        self,

        tag,

        vertices,

        colors=None,

        faces=None,

        config_dict=None,

        global_step=None,

        walltime=None,

    ):

        

        torch._C._log_api_usage_once("tensorboard.logging.add_mesh")

        self._get_file_writer().add_summary(

            mesh(tag, vertices, colors, faces, config_dict), global_step, walltime

        )



    def flush(self):

        

        if self.all_writers is None:

            return

        for writer in self.all_writers.values():

            writer.flush()



    def close(self):

        if self.all_writers is None:

            return                       

        for writer in self.all_writers.values():

            writer.flush()

            writer.close()

        self.file_writer = self.all_writers = None



    def __enter__(self):

        return self



    def __exit__(self, exc_type, exc_val, exc_tb):

        self.close()

