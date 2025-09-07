 

                                                                

                 

 

                                                                     

                     

 

                                                                        

                            



                                                                               

                                                                             

                                                                               

 

import os

import sys



import functorch





                                                                    

                                              





RELEASE = os.environ.get("RELEASE", False)



sys.path.insert(0, os.path.abspath(".."))

import pytorch_sphinx_theme2





                                                                           



                                                              



                                                                     

                                                                     

       

extensions = [

    "sphinx.ext.autodoc",

    "sphinx.ext.autosummary",

    "sphinx.ext.doctest",

    "sphinx.ext.intersphinx",

    "sphinx.ext.todo",

    "sphinx.ext.coverage",

    "sphinx.ext.napoleon",

    "sphinx.ext.viewcode",

                            

    "sphinx.ext.autosectionlabel",

    "sphinx_copybutton",

    "myst_nb",

]



                                                    



                                       

                             

numpydoc_show_class_members = False



                                                                   

                                                                 

                                                           

autosectionlabel_prefix_document = True



                                           

nb_execution_mode = "off"



               

 

 



katex_prerender = True



napoleon_use_ivar = True



                                       

autosummary_generate = True



                                                                        

templates_path = [

    "_templates",

    os.path.join(os.path.dirname(pytorch_sphinx_theme2.__file__), "templates"),

]

                                     

                                                      

 

                                 

source_suffix = ".rst"



                              

master_doc = "index"



                                        

project = "functorch"

copyright = "PyTorch Contributors"

author = "PyTorch Contributors"

functorch_version = str(functorch.__version__)



                                                                              

                                                                           

                  

 

                        

                              

version = "nightly (" + functorch_version + ")"

                                                 

                                     

release = "nightly"



                             

                                                                   

                                                                     

if RELEASE:

    raise RuntimeError("NYI")

                                                             

                                               

                           

                                                                              

                                     

           

                                                                                            

                                                   

                       



                                                                          

                                    

 

                                                                       

                                                                   

language = "en"



                                                                      

                                                      

                                                                   

exclude_patterns = ["notebooks/colab**", "notebooks/_src/**"]



                                                              

pygments_style = "sphinx"



                                                                           

todo_include_todos = True



                               

autodoc_inherit_docstrings = False



                                                                

autodoc_typehints = "none"



                                                                              

autodoc_docstring_signature = True



                               

 

                    

                                                                                           





                                                                           

 

                                                                           

                           

 

 

 



html_theme = "pytorch_sphinx_theme2"

html_theme_path = [pytorch_sphinx_theme2.get_html_theme_path()]



                                                                             

                                                                   

                

 



switcher_version = "main" if not RELEASE else version



html_theme_options = {

    "icon_links": [

        {

            "name": "X",

            "url": "https://x.com/PyTorch",

            "icon": "fa-brands fa-x-twitter",

        },

        {

            "name": "GitHub",

            "url": "https://github.com/pytorch/pytorch",

            "icon": "fa-brands fa-github",

        },

        {

            "name": "PyTorch Forum",

            "url": "https://discuss.pytorch.org/",

            "icon": "fa-brands fa-discourse",

        },

        {

            "name": "PyPi",

            "url": "https://pypi.org/project/torch/",

            "icon": "fa-brands fa-python",

        },

    ],

    "collapse_navigation": False,

    "display_version": True,

    "pytorch_project": "functorch",

    "navigation_with_keys": True,

    "analytics_id": "UA-117752657-2",

    "logo": {"text": "Home"},

    "switcher": {

        "json_url": "https://pytorch.org/functorch/functorch-versions.json",

        "version_match": switcher_version,

    },

    "navbar_start": ["version-switcher"],

}



theme_variables = pytorch_sphinx_theme2.get_theme_variables()



html_context = {

    "theme_variables": theme_variables,

    "display_github": True,

    "github_url": "https://github.com",

    "github_user": "pytorch",

    "github_repo": "pytorch",

    "feedback_url": "https://github.com/pytorch/pytorch",

    "github_version": "main",

    "doc_path": "functorch/docs/source",

    "library_links": theme_variables.get("library_links", []),

    "community_links": theme_variables.get("community_links", []),

    "language_bindings_links": html_theme_options.get("language_bindings_links", []),

}



                                                                             

                                                                             

                                                                         

html_static_path = ["_static"]



html_css_files = [

    "css/custom.css",

    "https://cdn.jsdelivr.net/npm/katex@0.10.0-beta/dist/katex.min.css",

]





                                                                       





                                                                           



                                              

htmlhelp_basename = "PyTorchdoc"





                                                                           



latex_elements = {

                                                  

     

                                 

                                               

     

                          

                                              

     

                     

                                    

     

                             

}



                                                             

                                         

                                                        

latex_documents = [

    (

        master_doc,

        "pytorch.tex",

        "PyTorch Documentation",

        "Torch Contributors",

        "manual",

    ),

]





                                                                           



                                           

                                                                  

man_pages = [(master_doc, "functorch", "functorch Documentation", [author], 1)]





                                                                           



                                                               

                                                 

                                         

texinfo_documents = [

    (

        master_doc,

        "functorch",

        "functorch Documentation",

        author,

        "functorch",

        "One line description of project.",

        "Miscellaneous",

    ),

]





                                                                              

intersphinx_mapping = {

    "python": ("https://docs.python.org/3", None),

    "numpy": ("https://numpy.org/doc/stable", None),

    "torch": ("https://pytorch.org/docs/stable/", None),

}



import sphinx.ext.doctest



                                                                          

                                                 

from docutils import nodes

from sphinx import addnodes

from sphinx.util.docfields import TypedField





                                                               

doctest_test_doctest_blocks = ""

doctest_default_flags = sphinx.ext.doctest.doctest.ELLIPSIS

doctest_global_setup = """
import torch
try:
    import torchvision
except ImportError:
    torchvision = None
"""





def patched_make_field(self, types, domain, items, **kw):

                                                                       

                                                              



                                           

    def handle_item(fieldarg, content):

        par = nodes.paragraph()

        par += addnodes.literal_strong("", fieldarg)                          

                                                                     

                                                             

        if fieldarg in types:

            par += nodes.Text(" (")

                                                                         

                                                             

                                                                

            fieldtype = types.pop(fieldarg)

            if len(fieldtype) == 1 and isinstance(fieldtype[0], nodes.Text):

                typename = "".join(n.astext() for n in fieldtype)

                typename = typename.replace("int", "python:int")

                typename = typename.replace("long", "python:long")

                typename = typename.replace("float", "python:float")

                typename = typename.replace("bool", "python:bool")

                typename = typename.replace("type", "python:type")

                par.extend(

                    self.make_xrefs(

                        self.typerolename,

                        domain,

                        typename,

                        addnodes.literal_emphasis,

                        **kw,

                    )

                )

            else:

                par += fieldtype

            par += nodes.Text(")")

        par += nodes.Text(" -- ")

        par += content

        return par



    fieldname = nodes.field_name("", self.label)

    if len(items) == 1 and self.can_collapse:

        fieldarg, content = items[0]

        bodynode = handle_item(fieldarg, content)

    else:

        bodynode = self.list_type()

        for fieldarg, content in items:

            bodynode += nodes.list_item("", handle_item(fieldarg, content))

    fieldbody = nodes.field_body("", bodynode)

    return nodes.field("", fieldname, fieldbody)





TypedField.make_field = patched_make_field



copybutton_prompt_text = r">>> |\.\.\. "

copybutton_prompt_is_regexp = True

