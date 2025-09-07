 

                                                            

                                                

 

                                                                

                 

 

                                                                     

                     

 

                                                                        

                            



                                                                               

                                                                             

                                                                               

 

                                                                               

                                                                         

                                                      



import os

import textwrap



                                          

import pytorch_sphinx_theme2





                                                                           



                                                                      

 

needs_sphinx = "3.1.2"

run_doxygen = os.environ.get("RUN_DOXYGEN", "false") == "true"



                                                                     

                                                                     

       

extensions = [

    "sphinx.ext.intersphinx",

] + (["breathe", "exhale"] if run_doxygen else [])



intersphinx_mapping = {"pytorch": ("https://pytorch.org/docs/main", None)}



                                                                    

                                            

                                                  

this_file_dir = os.path.abspath(os.path.dirname(__file__))

doxygen_xml_dir = os.path.join(

    os.path.dirname(this_file_dir),                        

    "build",                              

    "xml",                                  

)

repo_root = os.path.dirname(               

    os.path.dirname(                    

        os.path.dirname(                        

            this_file_dir                               

        )

    )

)



breathe_projects = {"PyTorch": doxygen_xml_dir}

breathe_default_project = "PyTorch"



                            

exhale_args = {

                                                                                

                                                                                

                                                                                

    "containmentFolder": "./api",

    "rootFileName": "library_root.rst",

    "rootFileTitle": "Library API",

    "doxygenStripFromPath": repo_root,

                                                                                

                                                                                

                                                                                

    "createTreeView": True,

    "exhaleExecutesDoxygen": True,

    "exhaleUseDoxyfile": True,

    "verboseBuild": True,

                                                                                

                                                                                

                                                                                

                                                        

                                             

                                                         

    "pageLevelConfigMeta": ":github_url: https://github.com/pytorch/pytorch",

                                                                                

                                                                                

                                                                                

                                                                             

    "contentsTitle": "Page Contents",

    "kindsWithContentsDirectives": ["class", "file", "namespace", "struct"],

                                                                        

    "listingExclude": [r".*Impl$"],

                                                                                

                                                                                

                                                                                

    "afterTitleDescription": textwrap.dedent(

        """
        Welcome to the developer reference for the PyTorch C++ API.
    """

    ),

}



                                                            

primary_domain = "cpp"



                                                             

highlight_language = "cpp"



                                                                        

                                 



theme_variables = pytorch_sphinx_theme2.get_theme_variables()



templates_path = [

    "_templates",

    os.path.join(os.path.dirname(pytorch_sphinx_theme2.__file__), "templates"),

]

                                     

                                                      

 

                                 

source_suffix = ".rst"



                              

master_doc = "index"



                                        

project = "PyTorch"

copyright = "PyTorch Contributors"

author = "PyTorch Contributors"



                                                                              

                                                                           

                  

 

                        

                              

version = "main"

                                                 

                                     

release = "main"



                                                                          

                                    

 

                                                                       

                                                                   

language = "en"



                                                                      

                                                      

                                                                   

exclude_patterns = []



                                                              

pygments_style = "sphinx"



                                                                           

todo_include_todos = True



                                                                           



                                                                           

                           

 

html_theme = "pytorch_sphinx_theme2"



                                                                             

                                                                   

                

 

html_theme_options = {

    "canonical_url": "https://pytorch.org/docs/stable/",

    "collapse_navigation": False,

    "logo": {"text": "Home"},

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

    "navbar_start": ["pytorch_version"],

    "display_version": True,

}



html_context = {

    "theme_variables": theme_variables,

    "github_url": "https://github.com",

    "github_user": "pytorch",

    "github_repo": "pytorch",

    "feedback_url": "https://github.com/pytorch/pytorch",

    "github_version": "main",

    "doc_path": "docs/cpp/source",

    "library_links": theme_variables.get("library_links", []),

    "community_links": theme_variables.get("community_links", []),

    "language_bindings_links": theme_variables.get("language_bindings_links", []),

}



                                     



                                                                             

                                                                             

                                                                         

                                     

html_static_path = [os.path.join(repo_root, "docs", "cpp", "source", "_static")]

html_css_files = ["cpp_theme.css"]



                                                                       



                                                                           



                                              

                                  





                                                                           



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





                                                                           



                                           

                                                                  

man_pages = [(master_doc, "PyTorch", "PyTorch Documentation", [author], 1)]





                                                                           



                                                               

                                                 

                                         

texinfo_documents = [

    (

        master_doc,

        "PyTorch",

        "PyTorch Documentation",

        author,

        "PyTorch",

        "One line description of project.",

        "Miscellaneous",

    ),

]

