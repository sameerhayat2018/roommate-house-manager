"""
Authors: Brandstetter, Schäfl, Mitterecker, Ramsauer, Rumetshofer, Schörgenhumer
Date: 13-11-2023

This file is part of the "Hands on AI I" lecture material. The following
copyright statement applies to all code within this file.

Copyright statement:
This material, no matter whether in printed or electronic form, may be used for
personal and non-commercial educational use only. Any reproduction of this
material, no matter whether as a whole or in parts, no matter whether in printed
or in electronic form, requires explicit prior acceptance of the authors.

Run this standalone app with: python app.py
For the OpenMP compatibility mode: python app.py --single_thread
Dependencies: shiny, shinywidgets, numpy, pandas, pillow, scipy,
plotly, torch, torchvision, scikit-learn. No local utility module is needed.
"""

import os
import sys

SINGLE_THREAD = "--single_thread" in sys.argv
if SINGLE_THREAD:
    # These variables must be set before importing NumPy, SciPy, sklearn, or PyTorch.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    sys.argv.remove("--single_thread")

from shiny import App, ui, render, reactive
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
import json
import asyncio
import functools
import inspect
import time

import torch
import torch.nn as nn
import random
from typing import Callable, Sequence, Union
from scipy.special import expit
from torch.utils.data import DataLoader, Dataset

from shinywidgets import output_widget, render_plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

if SINGLE_THREAD:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
Coefficients = tuple[tuple[float, ...], ...]
FASHION_LABELS = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                  "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class BinaryDataset(Dataset):
    """Select two classes and remap them to labels 0 and 1."""
    def __init__(self, dataset, classes):
        self.dataset = dataset
        self.classes = tuple(classes)
        targets = np.asarray(dataset.targets)
        self.indices = np.flatnonzero(np.isin(targets, self.classes)).tolist()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        return image, int(label == self.classes[1])


def number(value, label, *, minimum=None, maximum=None, integer=False):
    """Validate browser inputs before they reach NumPy or a training loop."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Enter a number for {label}.") from None
    if not np.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    if integer and not result.is_integer():
        raise ValueError(f"{label} must be a whole number.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    if maximum is not None and result > maximum:
        raise ValueError(f"{label} must be at most {maximum}.")
    return int(result) if integer else result


def user_action(fn):
    """Report invalid input/download failures without terminating the Shiny session."""
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_action(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except (ValueError, OSError, RuntimeError, OverflowError) as exc:
                ui.notification_show(str(exc), type="error", duration=8)
        return async_action

    @functools.wraps(fn)
    def action(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, OSError, RuntimeError, OverflowError) as exc:
            ui.notification_show(str(exc), type="error", duration=8)
    return action


def training_parameters(epochs, learning_rate, momentum):
    return (int(number(epochs, "Iterations/epochs", minimum=1, integer=True)),
            number(learning_rate, "Learning rate", minimum=1e-5),
            number(momentum, "Momentum", minimum=0, maximum=0.99))


def parameter_grid(bounds, count):
    lower, upper = bounds
    return np.linspace(float(lower), float(upper), int(count))

# Data and training helpers, inlined from the course utilities.

def set_seed(seed: int = 42) -> None:
    """
    Set seed for all underlying (pseudo) random number sources.

    :param seed: Seed to be used.
    """
    seed = int(number(seed, "Seed", minimum=0, maximum=2**32 - 1, integer=True))
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataset(num_pairs: int, variance: Union[int, float],
                coefficients: Sequence[Union[int, float]] = (0.241, 0.422)) -> pd.DataFrame:
    """
    Create dataset consisting of randomly generated (x, y) pairs.

    :param num_pairs: Amount of (x, y) pairs to generate.
    :param variance: Standard deviation of the additive noise.
    :param coefficients: Coefficients of underlying polynomial regression model.
    :return: Dataset/data frame consisting of randomly generated (x, y) pairs.
    """
    assert num_pairs >= 1, 'At least one pair has to be generated.'
    assert variance >= 0, 'Variance has to be non-negative.'
    x, y = np.random.randn(num_pairs), np.zeros(num_pairs)
    for degree, coefficient in enumerate(coefficients):
        y += coefficient * x ** degree
    if variance > 0:
        y += variance * np.random.randn(num_pairs)
    return pd.DataFrame({"x": x, "y": y})


def get_dataset_unknown(num_pairs: int, variance: Union[int, float], degree_max: int = 6) -> pd.DataFrame:
    """
    Create dataset consisting of randomly generated (x, y) pairs using random coefficients.

    :param num_pairs: Amount of (x, y) pairs to generate.
    :param variance: Standard deviation of the additive noise.
    :param degree_max: Upper bound (inclusive) of random polynomial degree.
    :return: Dataset/data frame consisting of randomly generated (x, y) pairs.
    """
    assert degree_max >= 1, 'At least a degree of 1 is required.'
    rnd_coefficients = np.random.randn(np.random.randint(low=2, high=degree_max + 2))
    return get_dataset(num_pairs=num_pairs, variance=variance, coefficients=rnd_coefficients.tolist())


def get_dataset_logistic(num_pairs: int, threshold: float = 0.5, variance: float = 0.0) -> pd.DataFrame:
    """
    Create classification dataset consisting of randomly generated (x, y) pairs.

    :param num_pairs: Amount of (x, y) pairs to generate.
    :param threshold: Class boundary applied after adding label noise.
    :param variance: Standard deviation of the noise used to derive labels.
    :return: Dataset/data frame consisting of randomly generated (x, y) pairs.
    """
    assert num_pairs >= 1, 'At least one pair has to be generated.'
    x = np.random.rand(num_pairs)
    labels = x + variance * np.random.randn(num_pairs) if variance else x
    y = (labels > threshold).astype(int)
    return pd.DataFrame({"x": x, "y": y})


def get_dataset_from_csv(path: str, delimiter: str = ',', ignore_header: bool = False) -> pd.DataFrame:
    """Load exactly two numeric features and a target; preserve headerless rows."""
    df = pd.read_csv(path, sep=delimiter, header=None if ignore_header else "infer")
    if df.shape[1] != 3:
        raise ValueError("The CSV must contain exactly two feature columns and one target column (last).")
    if len(df) < 2:
        raise ValueError("The CSV must contain at least two samples.")
    if ignore_header:
        df.columns = ["x0", "x1", "y"]
    if df.isna().any().any():
        raise ValueError("The CSV contains missing values. Fill or remove them before uploading.")
    for column in df.columns[:-1]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not np.isfinite(df.iloc[:, :-1].to_numpy(dtype=float)).all():
        raise ValueError("Feature values must be finite numbers.")
    if df.iloc[:, -1].nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")
    return df


def _image_loaders(dataset_name, batch_size, horizontal_flip_p, vertical_flip_p, invert,
                   train_store_path, test_store_path, seed):
    """Train on clean images; apply the selected perturbations only to evaluation."""
    import torchvision

    batch_size = int(number(batch_size, "Batch size", minimum=1, integer=True))
    horizontal_flip_p = number(horizontal_flip_p, "Horizontal flip probability", minimum=0, maximum=1)
    vertical_flip_p = number(vertical_flip_p, "Vertical flip probability", minimum=0, maximum=1)
    set_seed(seed)
    transforms = torchvision.transforms
    normalize = transforms.Normalize(mean=0.1307, std=0.3081)
    train_transform = transforms.Compose([transforms.ToTensor(), normalize])
    evaluation_transforms: list[Callable] = [transforms.ToTensor()]
    if invert:
        # ToTensor scales uint8 pixels to [0, 1].
        evaluation_transforms.append(transforms.Lambda(lambda x: 1.0 - x))
    if horizontal_flip_p:
        evaluation_transforms.append(transforms.RandomHorizontalFlip(p=horizontal_flip_p))
    if vertical_flip_p:
        evaluation_transforms.append(transforms.RandomVerticalFlip(p=vertical_flip_p))
    evaluation_transforms.append(normalize)
    dataset_type = getattr(torchvision.datasets, dataset_name)
    train = dataset_type(root=str(train_store_path), train=True, download=True, transform=train_transform)
    test = dataset_type(root=str(test_store_path), train=False, download=True,
                        transform=transforms.Compose(evaluation_transforms))
    generator = torch.Generator().manual_seed(int(seed))
    return (DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0),
            DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0))


def get_dataset_mnist(batch_size: int, horizontal_flip_p: float = 0.0, vertical_flip_p: float = 0.0, invert=False,
                      train_store_path=RESOURCE_DIR, test_store_path=RESOURCE_DIR, seed=42):
    return _image_loaders("MNIST", batch_size, horizontal_flip_p, vertical_flip_p, invert,
                          train_store_path, test_store_path, seed)


def get_dataset_fashionmnist(batch_size: int, horizontal_flip_p: float = 0.0, vertical_flip_p: float = 0.0, invert=False,
                             train_store_path=RESOURCE_DIR, test_store_path=RESOURCE_DIR, seed=42):
    return _image_loaders("FashionMNIST", batch_size, horizontal_flip_p, vertical_flip_p, invert,
                          train_store_path, test_store_path, seed)


def minimize_mse(dataset: pd.DataFrame, degree: int = 1) -> list[float]:
    """
    Minimize the mean squared error of a dataset given a polynomial of a specified degree.

    :param dataset: Dataset/data frame consisting of (x, y) pairs.
    :param degree: Degree of the polynomial (i.e. number of coefficients - 1).
    :return: Coefficients minimizing the mean squared error of a polynomial of the specified degree.
    """
    assert all((type(dataset) == pd.DataFrame, len(dataset.shape) == 2)), 'Invalid dataset (must be 2D pd.DataFrame).'
    assert degree >= 0, 'The degree of the polynomial has to be non-negative.'
    if degree >= len(dataset) or dataset.iloc[:, 0].nunique() <= degree:
        raise ValueError("Use a polynomial degree smaller than the number of distinct samples.")
    return np.polyfit(x=dataset[dataset.columns[0]], y=dataset[dataset.columns[1]], deg=degree).tolist()[::-1]


def minimize_bce(dataset: pd.DataFrame, iterations: int, learning_rate: float,
                 momentum: float) -> Coefficients:
    """Fit one binary logistic-regression logit with BCE."""
    data = torch.from_numpy(dataset.iloc[:, :-1].to_numpy(dtype=np.float32, copy=True))
    targets = torch.from_numpy(dataset.iloc[:, -1].to_numpy(dtype=np.float32, copy=True)).reshape(-1, 1)
    classifier = nn.Linear(data.shape[1], 1)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=learning_rate, momentum=momentum)
    loss_criterion = nn.BCEWithLogitsLoss()
    for _ in range(iterations):
        optimizer.zero_grad()
        loss = loss_criterion(classifier(data), targets)
        if not torch.isfinite(loss):
            raise ValueError("Training diverged. Reduce the learning rate and try again.")
        loss.backward()
        optimizer.step()
    return ((float(classifier.bias.detach()[0]), *classifier.weight.detach()[0].tolist()),)


def predict_binary(dataset, coefficients):
    """Predict class 0/1 from a single fitted logit."""
    values = dataset.to_numpy() if isinstance(dataset, pd.DataFrame) else np.asarray(dataset)
    intercept, *weights = coefficients[0]
    return (expit(values @ np.asarray(weights) + intercept) >= 0.5).astype(int)


app_ui = ui.page_fluid(

    ui.tags.head(
        ui.tags.link(
            rel="stylesheet",
            href="https://cdn.jsdelivr.net/npm/bootswatch@5.3.0/dist/pulse/bootstrap.min.css"
        ),
        ui.tags.style("""
        /* Remove border around nav tabs and sidebar panels */
        .nav-tabs {
            border: none !important;
            box-shadow: none !important;
        }
        /* Optional: remove background highlight so it blends fully */
        .tab-content {
            background-color: transparent !important;
        }
        """),
        ui.tags.style("""
            /* Remove border around nav tabs and sidebar panels */
            .nav-tabs {
                border: none !important;
                box-shadow: none !important;
            }
            .tab-content {
                background-color: transparent !important;
            }

            /* Generic container that fills its parent (card) */
            .app-plot-container {
                width: 100%;
                height: 100%;
                display: flex;
                justify-content: center;
                align-items: center;
                margin-left: auto;
                margin-right: auto;
            }

            /* First child = output_widget's outer <div> */
            .app-plot-container > * {
                width: 100%;
                height: 100%;
            }

            /* Plotly's inner div */
            .app-plot-container > * > div {
                width: 100%;
                height: 100%;
            }
        """),
        ui.tags.link(
            rel="stylesheet",
            href="https://cdn.jsdelivr.net/npm/katex@0.16.0/dist/katex.min.css",
            crossorigin="anonymous"
        ),
        ui.tags.script(src="https://cdn.jsdelivr.net/npm/katex@0.16.0/dist/katex.min.js"),
        ui.tags.script(src="https://cdn.jsdelivr.net/npm/katex@0.16.0/dist/contrib/auto-render.min.js"),
        ui.tags.script("""
            document.addEventListener('DOMContentLoaded', function() {
                renderMathInElement(document.body);
            });
        """),
    ),

    ui.h2("Hands-on AI I - Unit 4: Linear and Logistic Regression", class_="text-center mb-4"),
    ui.navset_tab(
        ui.nav_panel(
            "Linear and Polynomial Regression",
            ui.tags.div(style="height: 15px;"),
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h4("Data"),
                    ui.input_radio_buttons(id="pr_choice", label= "",choices=["Custom", "Random", "Classes"], selected="Custom"),
                    ui.input_numeric("pr_seed", "Seed", 42, min=0),
                    ui.input_numeric("pr_n", "Number of samples", 200, min=5, max=50_000),
                    ui.panel_conditional("input.pr_choice!='Classes'",
                        ui.input_numeric("pr_var", "Noise (σ)", 0.5, min=0.0, step=0.1),
                    ),
                    ui.panel_conditional("input.pr_choice=='Custom'",
                        ui.input_text("pr_true_c", "Coefficients (d; k; ...)", "0.422;0.241")
                    ),
                    ui.input_action_button("pr_make", "Generate data", class_="btn-primary"),

                    ui.hr(),
                    ui.h4("Model"),
                    ui.input_slider("pr_deg", "Polynomial degree", min=0, max=10, value=1),
                    ui.input_checkbox("pr_fit", "Show fitted model"),
                    ui.panel_conditional("input.pr_choice=='Custom'",
                        ui.input_checkbox("pr_true_coefs", "Show true model"),
                    ),
                ),
                ui.navset_card_pill(
                    ui.nav_panel("Plot",
                            ui.div(
                                output_widget("pr_plot_model", width="100%", height="720px", fillable=True),
                                class_="app-plot-container"
                            ),
                    ),
                    ui.nav_panel("Data (head)",
                        ui.output_data_frame("pr_head")
                    ),
                    ui.nav_panel("Loss",
                        ui.p("Explore the mean squared error of the straight-line model g(x) = d + k x."),
                        ui.layout_columns(
                            ui.input_slider("linear_loss_d", "Intercept (d)", -10.0, 10.0, [-1, 1], step=0.01),
                            ui.input_slider("linear_loss_k", "Slope (k)", -10.0, 10.0, [-1, 1], step=0.01),
                            ui.input_slider("linear_loss_grid", "Grid points", 101, 501, 101, step=50),
                        ),
                        ui.input_checkbox("linear_loss_3d", "3D"),
                        output_widget("linear_loss_landscape", height="720px", fillable=True),
                    ),
                    ui.nav_panel("Parameter Tweaking",
                        ui.p("Adjust the parameters of the linear model and observe the fitted model below."),
                        ui.tags.div(style="height: 15px;"),
                        ui.layout_columns(
                            ui.input_numeric("linear_custom_d", "Intercept (d)", 0.0, step=0.1),
                            ui.input_numeric("linear_custom_k", "Slope (k)", 0.0, step=0.1),
                        ),
                        ui.output_text("linear_custom_mse"),
                        ui.tags.div(style="height: 15px;"),
                        output_widget("linear_fitted_model_custom", height="720px", fillable=True),
                    ),
                    ui.nav_panel("Model Fitting",
                        output_widget("linear_fitted_model_polyfit", height="720px", fillable=True),
                    ),
                ),
                ui.card(
                    ui.card_header("Results"),
                    ui.output_text_verbatim("pr_fitted_coeffs"),
                    ui.output_text_verbatim("pr_mse")
                )            
            ),
        ),
        ui.nav_panel(
            "Logistic Regression (1D)",
            ui.tags.div(style="height: 15px;"),
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h4("Data"),
                    ui.input_numeric("lc_seed", "Seed", 42),
                    ui.input_numeric("lc_n", "Samples", 200, min=10, max=50_000),
                    ui.input_slider("lc_noise", "Label noise (σ)", 0.0, 2.0, 0.0, step=0.05),
                    ui.input_slider("lc_threshold", "Threshold (for labels)", 0.0, 1.0, 0.5, step=0.01),
                    ui.input_action_button("lc_make", "Generate data", class_="btn-primary"),
                    ui.hr(),
                ),
                ui.navset_card_pill(
                    ui.nav_panel("Data & Decision Function",
                            ui.div(
                                output_widget("lc_plot", width="100%", height="720px", fillable=True),
                                class_="app-plot-container",
                            ),
                    ),
                    ui.nav_panel("Loss",
                        ui.layout_columns(
                            ui.input_slider("logistic_loss_d", "Intercept (d)", -10.0, 10.0, [-10, 10], step=0.01),
                            ui.input_slider("logistic_loss_k", "Slope (k)", -10.0, 10.0, [-10, 10], step=0.01),
                            ui.input_slider("logistic_loss_grid", "Grid points", 101, 501, 101, step=50),
                        ),
                        ui.tags.div(style="height: 15px;"),
                        ui.input_checkbox("logistic_loss_3d", "3D"),
                        ui.panel_conditional("!input.logistic_loss_3d",
                            ui.input_checkbox("show_gradient", "Show gradient"),
                        ),
                        output_widget("logistic_loss_landscape", height="720px", fillable=True),
                    ),
                    ui.nav_panel("Parameter Tweaking",
                        ui.p("Adjust the slope and intercept of the logistic model and observe the fitted model below."),
                        ui.tags.div(style="height: 15px;"),
                        ui.layout_columns(
                            ui.input_numeric("logistic_custom_k", "Slope (k)", 0.0, step=0.1),
                            ui.input_numeric("logistic_custom_d", "Intercept (d)", 0.0, step=0.1),
                        ),
                        ui.tags.div(style="height: 15px;"),
                        output_widget("logistic_fitted_model_custom", height="720px", fillable=True),
                    ),
                    ui.nav_panel("Gradient Descent",
                        ui.layout_column_wrap(
                            ui.input_numeric("sgd_start_d", "Start d", 7.5, step=0.1),
                            ui.input_numeric("sgd_start_k", "Start k", -6.0, step=0.1),
                            ui.input_numeric("sgd_iterations", "Iterations", 1000, min=1, step=10),
                            ui.input_numeric("sgd_learning_rate", "Learning rate", 0.01, min=1e-5, step=0.01),
                            ui.input_numeric("sgd_momentum", "Momentum", 0.9, min=0.0, max=0.99, step=0.01),
                        ),
                        ui.input_action_button("do_gradient", "Run Gradient Descent", class_="btn-success mt-3", width="23%"),
                        # 15 px vertical spacing
                        ui.tags.div(style="height: 15px;"),
                        ui.output_text_verbatim("sgd_result"),
                        ui.tags.div(style="height: 15px;"),
                        ui.input_checkbox("logistic_gradient_3d", "3D view"),
                        output_widget("logistic_gradient", height="720px", fillable=True),
                    ),
                    ui.nav_panel("Fitted Model",
                        ui.output_text("logistic_fitted_accuracy"),
                        output_widget("logistic_fitted_model", height="720px", fillable=True),
                    ),
                    ui.nav_panel("Sigmoid function",
                        ui.card(
                            ui.div(
                                output_widget("lc_sigmoid", width="100%", height="720px", fillable=True),
                                class_="app-plot-container",
                            ),
                        ),
                    ),
                ),
            ),
        ),
        ui.nav_panel("Logistic Regression (2D)",
            ui.tags.div(style="height: 15px;"),
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h4("Data"),
                    ui.input_numeric("lc_seed_2d", "Seed", 42),
                    ui.input_radio_buttons("lc_source_2d", "Source", ["Example data", "Upload CSV"], selected="Example data"),
                    ui.panel_conditional("input.lc_source_2d=='Upload CSV'",
                        ui.input_file("lc_file_2d", "Upload CSV", multiple=False, accept=[".csv"]),
                        ui.input_checkbox("lc_ignore_header_2d", "CSV has no header (auto-name columns)"),
                    ),
                    ui.p("Two numeric feature columns, followed by a class label column."),
                    ui.input_action_button("lc_make_2d", "Generate / load data", class_="btn-primary"),
                    ui.hr(),
                    ui.h4("Train/Test split"),
                    ui.input_numeric("lc_split_2d", "Train fraction", 0.8, min=0.1, max=0.9, step=0.05),
                    ui.hr(),
                    ui.h4("Training"),
                    ui.input_numeric("lc_epochs_2d", "Iterations", 20, min=1),
                    ui.input_numeric("lc_lr_2d", "Learning rate", 0.1, min=1e-5, step=0.05),
                    ui.input_numeric("lc_mom_2d", "Momentum", 0.0, min=0.0, max=0.99, step=0.05),
                    ui.input_action_button("lc_train_2d", "Train classifier", class_="btn-primary"),
                ),
                ui.card(
                    ui.card_header("Ground truth"),
                    ui.div(
                        output_widget("lc_plot_2d", width="100%", height="100%"),
                        class_="app-plot-container"
                    ),
                height="500px"),
                ui.card(
                    ui.card_header("Results"),
                    ui.div(
                        output_widget("lc_plot_prect_2d", width="100%", height="100%"),
                        class_="app-plot-container"
                    ),
                    ui.output_text_verbatim("lc_coeffs_txt_2d"),
                    ui.output_text_verbatim("lc_metrics_2d"),
                height="420px"),
            ),
        ),
        ui.nav_panel(
            "(Fashion-)MNIST",
            ui.tags.div(style="height: 15px;"),
            ui.card(
                ui.card_header("About the MNIST and Fashion-MNIST datasets"),
                ui.tags.p(
                    "MNIST and Fashion-MNIST contain 28x28-pixel grayscale images. "
                    "In Unit 4 we use only two classes at a time: digits 0 and 1, or T-shirts and ankle boots. ",
                    "The image is flattened to 784 input values before binary logistic regression is applied."
                ),
            ),
            ui.card(
                ui.card_header("MNIST"),
                ui.div(
                    output_widget("mnist_samples", width="100%", height="100%"),
                    class_="app-plot-container"
                ),
                height="420px"
            ),
            # bit of vertical space
            ui.tags.br(),
            ui.card(
                ui.card_header("Fashion-MNIST"),
                ui.div(
                    output_widget("fashionmnist_samples", width="100%", height="100%"),
                    class_="app-plot-container"
                ),
                height="420px"
            ),
        ),
        ui.nav_panel(
            "Binary Image Classification",
            ui.tags.div(style="height: 15px;"),
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h4("Dataset"),
                    ui.input_select(
                        "mn_ds",
                        "Dataset",
                        {"mnist": "MNIST: 0 vs 1", "fashion": "Fashion-MNIST: T-shirt vs ankle boot"},
                        selected="fashion",
                    ),
                    ui.input_numeric("mn_seed", "Seed", 42, min=0),
                    ui.input_numeric("mn_batch", "Batch size", 256, min=8, max=1024),
                    ui.hr(),
                    ui.h4("Training"),
                    ui.input_numeric("mn_epochs", "Epochs", 3, min=1),
                    ui.input_numeric("mn_lr", "Learning rate", 0.1, min=1e-5, step=0.05),
                    ui.input_numeric("mn_mom", "Momentum", 0.9, min=0.0, max=0.99, step=0.05),
                    ui.input_action_button("mn_train", "Train", class_="btn-primary"),
                    ui.hr(),
                    ui.h4("Evaluation"),
                    ui.input_action_button("mn_eval", "Evaluate", class_="btn-primary"),
                    ui.input_checkbox("mn_invert", "Invert pixels"),
                    ui.input_checkbox("mn_hflip", "Horizontal flip"),
                    
                ),
                ui.card(
                    ui.card_header("Training"),
                    ui.output_text("mn_status_text"),
                ),
                ui.card(
                    ui.card_header("Sample predictions on test set"),
                    output_widget("mn_examples", height="420px"),
                ),
                ui.card(
                    ui.card_header("Evaluation on test set"),
                    ui.output_text("mn_acc"),
                    ui.div(
                        output_widget("mn_cm", width="100%", height="100%"),
                        class_="app-plot-container",
                    ),
                    height="500px",
                ),
            ),
        ),
        ui.nav_panel(
            "Analysis",
            ui.tags.div(style="height: 15px;"),
            ui.card(
                ui.card_header("Misclassified examples with sigmoid probabilities"),
                ui.output_ui("mn_mis_table"),
            ),
        ),
    ),
)

# -----------------------------------------------------------------------------
# Server helpers
# -----------------------------------------------------------------------------
def _df_head(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    try:
        return df.head(n)
    except Exception:
        return pd.DataFrame()


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))

def _sigmoid(x):
    return expit(x)


def model_linear(x, d, k):
    return d + k * x


def model_logistic(x, d, k):
    return expit(model_linear(x, d, k))


def loss_linear(dataset, d, k):
    predictions = model_linear(dataset.x.to_numpy(), d, k)
    return np.mean((dataset.y.to_numpy() - predictions) ** 2, axis=-1)


def loss_logistic(dataset, d, k):
    logits = model_linear(dataset.x.to_numpy(), d, k)
    # Binary cross-entropy computed directly from logits for numerical stability.
    return np.mean(np.maximum(logits, 0) - dataset.y.to_numpy() * logits
                   + np.log1p(np.exp(-np.abs(logits))), axis=-1)


def loss_grad_logistic(dataset, d, k):
    x = dataset.x.to_numpy()
    delta = model_logistic(x, d, k) - dataset.y.to_numpy()
    return np.mean(delta, axis=-1), np.mean(x * delta, axis=-1)


def run_logistic_gradient_descent(dataset, d, k, steps, learning_rate, momentum):
    """Return one trajectory and its losses for all gradient descent displays."""
    if (steps < 1 or int(steps) != steps or not np.isfinite([d, k, learning_rate, momentum]).all()
            or learning_rate <= 0 or not 0 <= momentum < 1):
        raise ValueError("Use finite parameters, at least one iteration, a positive learning rate, and 0 ≤ momentum < 1.")
    trajectory = np.empty((steps + 1, 2))
    losses = np.empty(steps + 1)
    position = np.array([d, k], dtype=float)
    velocity = np.zeros(2)
    trajectory[0] = position
    losses[0] = loss_logistic(dataset, *position)
    for step in range(1, steps + 1):
        gradient = np.asarray(loss_grad_logistic(dataset, *position))
        # Preserve the momentum convention used in the original course demo.
        velocity = momentum * velocity - (1 - momentum) * gradient
        position = position + learning_rate * velocity
        if not np.isfinite(position).all():
            raise ValueError("The parameters diverged. Reduce the learning rate and run again.")
        trajectory[step] = position
        losses[step] = loss_logistic(dataset, *position)
        if not np.isfinite(losses[step]):
            raise ValueError("The loss diverged. Reduce the learning rate and run again.")
    return trajectory, losses


def _empty_demo_plot(message="Click 'Generate data' to start"):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(template="plotly_white")
    return fig


def plot_demo_model(dataset, d, k, *, logistic=False, title="Custom model"):
    if dataset.empty:
        return _empty_demo_plot()
    try:
        d = number(d, "Intercept (d)")
        k = number(k, "Slope (k)")
    except ValueError as exc:
        return _empty_demo_plot(str(exc))
    fig = go.Figure(go.Scatter(x=dataset.x, y=dataset.y, mode="markers", name="Data",
                              marker=dict(color=dataset.y if logistic else "black", colorscale="Viridis", size=7)))
    x = np.linspace(dataset.x.min(), dataset.x.max(), 200)
    model = model_logistic if logistic else model_linear
    loss = loss_logistic if logistic else loss_linear
    fig.add_trace(go.Scatter(x=x, y=model(x, d, k), mode="lines", name="Model",
                             line=dict(color="#1f77b4", width=2)))
    fig.update_layout(xaxis_title="x", yaxis_title="P(y = 1)" if logistic else "y", template="plotly_white",
                      title=f"{title}: d = {d:.3f}, k = {k:.3f}, loss = {loss(dataset, d, k):.3f}")
    return fig


def plot_loss_landscape(loss_fn, dataset, d, k, *, show_3d=False, grad_fn=None, history=None, title="Loss landscape"):
    """Plot a full-width contour or 3D surface, optionally with a GD trajectory."""
    if dataset.empty:
        return _empty_demo_plot()
    D, K = np.meshgrid(d, k, indexing="ij")
    flat_d, flat_k = D.ravel(), K.ravel()
    values = np.empty(flat_d.size)
    # Bound temporary arrays when the app uses a large dataset or a fine grid.
    batch = max(1, 1_000_000 // len(dataset))
    for start in range(0, len(values), batch):
        stop = start + batch
        values[start:stop] = loss_fn(dataset, flat_d[start:stop, None], flat_k[start:stop, None])
    landscape = values.reshape(D.shape)
    fig = go.Figure()
    if show_3d:
        fig.add_trace(go.Surface(x=k, y=d, z=landscape, coloraxis="coloraxis", name="Loss surface",
                                 hovertemplate="k=%{x:.3f}<br>d=%{y:.3f}<br>loss=%{z:.4f}<extra></extra>"))
    else:
        fig.add_trace(go.Contour(x=k, y=d, z=landscape, coloraxis="coloraxis", name="Loss",
                             contours=dict(coloring="heatmap"), line=dict(color="white", width=0.5),
                             hovertemplate="k=%{x:.3f}<br>d=%{y:.3f}<br>loss=%{z:.4f}<extra></extra>"))
    if grad_fn is not None and not show_3d:
        # Coarse arrows keep the gradient field legible and inexpensive.
        stride = max(1, len(d) // 15)
        arrow_d, arrow_k = D[::stride, ::stride], K[::stride, ::stride]
        gradients = np.array([grad_fn(dataset, di, ki)
                              for di, ki in zip(arrow_d.ravel(), arrow_k.ravel())], dtype=float)
        # Use a common scale in axis coordinates so arrow direction and relative length remain meaningful.
        span_d, span_k = float(np.ptp(d)), float(np.ptp(k))
        largest = np.max(np.hypot(gradients[:, 0] / span_d, gradients[:, 1] / span_k))
        scale = 0.045 / largest if largest > 0 else 0.0
        for di, ki, (gd, gk) in zip(arrow_d.ravel(), arrow_k.ravel(), gradients):
            if gd == 0 and gk == 0:
                continue
            fig.add_annotation(x=ki + scale * gk, y=di + scale * gd, ax=ki, ay=di,
                               xref="x", yref="y", axref="x", ayref="y", text="",
                               showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1, arrowcolor="white")
    if history is not None:
        trajectory, losses = history
        steps = np.arange(len(trajectory))
        if show_3d:
            fig.add_trace(go.Scatter3d(x=trajectory[:, 1], y=trajectory[:, 0], z=losses, mode="lines+markers",
                                       name="GD trajectory", line=dict(color="cyan", width=4),
                                       marker=dict(size=2), customdata=steps,
                                       hovertemplate="Step %{customdata}<br>k=%{x:.3f}<br>d=%{y:.3f}<br>loss=%{z:.4f}<extra></extra>"))
        else:
            fig.add_trace(go.Scatter(x=trajectory[:, 1], y=trajectory[:, 0], mode="lines+markers",
                                 name="GD trajectory", line=dict(color="cyan"), marker=dict(size=3),
                                 customdata=np.column_stack([steps, losses]),
                                 hovertemplate="Step %{customdata[0]:.0f}<br>k=%{x:.3f}<br>d=%{y:.3f}<br>loss=%{customdata[1]:.4f}<extra></extra>"))
        for index, name, symbol, color in ((0, "Start", "circle", "white"), (-1, "Final", "star", "cyan")):
            if show_3d:
                fig.add_trace(go.Scatter3d(x=[trajectory[index, 1]], y=[trajectory[index, 0]], z=[losses[index]],
                                           mode="markers", name=name, marker=dict(color=color, size=6,
                                           symbol="circle" if index == 0 else "diamond", line=dict(color="black", width=1))))
            else:
                fig.add_trace(go.Scatter(x=[trajectory[index, 1]], y=[trajectory[index, 0]], mode="markers",
                                     name=name, marker=dict(symbol=symbol, color=color, size=11,
                                                            line=dict(color="black", width=1))))
    if show_3d:
        fig.update_layout(scene=dict(xaxis_title="Slope (k)", yaxis_title="Intercept (d)", zaxis_title="Loss"))
    else:
        fig.update_xaxes(title_text="Slope (k)", range=[float(k[0]), float(k[-1])])
        fig.update_yaxes(title_text="Intercept (d)", range=[float(d[0]), float(d[-1])],
                         scaleanchor="x", scaleratio=1, constrain="domain")
    fig.update_layout(title=title, template="plotly_white", margin=dict(l=55, r=25, t=65, b=60),
                      coloraxis=dict(colorscale="Magma", colorbar=dict(title="Loss", len=0.75)),
                      legend=dict(orientation="h", y=-0.15))
    return fig


def plot_image_grid(images, labels):
    """Show up to nine normalized dataset images with square pixels and intensity hover."""
    count = min(9, len(images))
    if count == 0:
        return _empty_demo_plot("No images to display")
    fig = make_subplots(rows=3, cols=3, subplot_titles=list(labels[:count]) + [""] * (9 - count),
                        horizontal_spacing=0.04, vertical_spacing=0.12)
    for index in range(count):
        pixels = np.clip(np.asarray(images[index]).squeeze() * .3081 + .1307, 0, 1)
        row, col = divmod(index, 3)
        fig.add_trace(go.Heatmap(z=pixels, zmin=0, zmax=1, colorscale="gray", showscale=False,
                                 hovertemplate="Column %{x}<br>Row %{y}<br>Intensity %{z:.3f}<extra></extra>"),
                      row=row + 1, col=col + 1)
    for index in range(9):
        row, col = divmod(index, 3)
        fig.update_xaxes(visible=False, constrain="domain", row=row + 1, col=col + 1)
        fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x" if index == 0 else f"x{index + 1}",
                          scaleratio=1, constrain="domain", row=row + 1, col=col + 1)
    fig.update_annotations(font_size=10)
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=25, b=10))
    return fig


# -----------------------------------------------------------------------------
# Server
# -----------------------------------------------------------------------------
def server(input, output, session):

    # -------------------- Polynomial Regression ------------------------------
    pr_df = reactive.Value(pd.DataFrame())
    pr_coeffs = reactive.Value[list[float] | None](None)
    pr_true_coefficients = reactive.Value[list[float] | None](None)


    @reactive.effect
    @reactive.event(input.pr_make)
    @user_action
    def _pr_make():
        set_seed(input.pr_seed())
        count = int(number(input.pr_n(), "Number of samples", minimum=5, maximum=50_000, integer=True))
        choice = input.pr_choice()
        true_coeffs = None
        if choice == "Classes":
            df = get_dataset_logistic(count)
        else:
            variance = number(input.pr_var(), "Noise", minimum=0)
            if choice == "Random":
                df = get_dataset_unknown(count, variance)
            elif choice == "Custom":
                try:
                    true_coeffs = [float(x.strip()) for x in input.pr_true_c().split(";")]
                except (ValueError, AttributeError):
                    raise ValueError("Enter finite coefficients separated by semicolons, e.g. 0.241;0.422.") from None
                if not true_coeffs or not np.isfinite(true_coeffs).all():
                    raise ValueError("All coefficients must be finite numbers.")
                df = get_dataset(count, variance, true_coeffs)
            else:
                raise ValueError("Choose a data source.")
        if not np.isfinite(df.to_numpy()).all():
            raise ValueError("The generated values are too large. Reduce the coefficients or noise.")
        pr_true_coefficients.set(true_coeffs)
        pr_df.set(df)

    @reactive.effect
    @user_action
    def _pr_fit():
        df = pr_df.get()
        degree = int(input.pr_deg())
        pr_coeffs.set(None)
        if not df.empty:
            pr_coeffs.set(minimize_mse(df, degree=degree))

    @output
    @render.text
    def pr_fitted_coeffs():
        coeffs = pr_coeffs.get()
        if coeffs is None:
            return "Generate data to fit the model."
        return json.dumps({"coefficients": coeffs}, indent=2)
 

    @output
    @render_plotly
    def pr_plot_model():
        df = pr_df.get()
        if df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="Click 'Generate data' to start",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            fig.update_layout(title="Polynomial regression", autosize=True)
            return fig

        x = df[df.columns[0]].to_numpy()
        y = df[df.columns[1]].to_numpy()

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                name="Data"
            )
        )

        coeffs = pr_coeffs.get()
        if input.pr_fit() and coeffs is not None:
            x_line = np.linspace(x.min(), x.max(), 300)
            y_line = np.zeros_like(x_line)
            for degree, c in enumerate(coeffs):
                y_line += c * (x_line ** degree)

            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name="Fitted model"
                )
            )

        true_coeffs = pr_true_coefficients.get()
        if input.pr_choice() == "Custom" and input.pr_true_coefs() and true_coeffs is not None:
            x_line = np.linspace(x.min(), x.max(), 300)
            y_true = np.zeros_like(x_line)
            for degree, c in enumerate(true_coeffs):
                y_true += c * (x_line ** degree)

            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_true,
                    mode="lines",
                    name="True model",
                    line=dict(dash="dash")
                )
            )

        fig.update_layout(
            xaxis_title=df.columns[0],
            yaxis_title=df.columns[1],
            template="plotly_white",
            autosize=True,
        )
        return fig



    @output
    @render.text
    def pr_mse():
        df = pr_df.get()
        coeffs = pr_coeffs.get()
        if df.empty or coeffs is None:
            return ""
        # Evaluate MSE on the training data
        x = df[df.columns[0]].to_numpy()
        y = df[df.columns[1]].to_numpy()
        y_hat = np.zeros_like(x)
        for degree, c in enumerate(coeffs):
            y_hat += c * (x ** degree)
        return f"Training MSE: {_mse(y, y_hat):.4f}"
    
    @output
    @render.data_frame
    def pr_head():
        return _df_head(pr_df.get())

    @output
    @render_plotly
    def linear_loss_landscape():
        return plot_loss_landscape(
            loss_linear, pr_df.get(),
            parameter_grid(input.linear_loss_d(), input.linear_loss_grid()),
            parameter_grid(input.linear_loss_k(), input.linear_loss_grid()),
            title="Linear loss landscape (MSE)",
            show_3d=input.linear_loss_3d(),
        )

    @output
    @render_plotly
    def linear_fitted_model_custom():
        return plot_demo_model(pr_df.get(), input.linear_custom_d(), input.linear_custom_k(),
                               title="Custom linear model")

    @output
    @render.text
    def linear_custom_mse():
        df = pr_df.get()
        if df.empty:
            return ""
        return f"Training MSE: {loss_linear(df, input.linear_custom_d(), input.linear_custom_k()):.4f}"

    @output
    @render_plotly
    def linear_fitted_model_polyfit():
        df = pr_df.get()
        if df.empty:
            return _empty_demo_plot()
        d, k = minimize_mse(df, degree=1)
        return plot_demo_model(df, d, k, title="Linear model fitted with least squares")

    # -------------------- Logistic Regression --------------------------------
    lc_df = reactive.Value(pd.DataFrame())
    lc_coeffs = reactive.Value[Coefficients | None](None)
    lc_acc = reactive.Value[float | None](None)
    gd_history = reactive.Value[tuple[np.ndarray, np.ndarray] | None](None)

    
    @output
    @render_plotly
    def lc_sigmoid():
        x = np.linspace(-10, 10, 400)
        y = _sigmoid(x)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name="σ(x)"
            )
        )

        # Decision threshold lines
        fig.add_shape(
            type="line",
            x0=x.min(), x1=x.max(), y0=0.5, y1=0.5,
            line=dict(dash="dash")
        )
        fig.add_shape(
            type="line",
            x0=0, x1=0, y0=y.min(), y1=y.max(),
            line=dict(dash="dash")
        )

        fig.update_layout(
            title="Sigmoid function",
            xaxis_title="x",
            yaxis_title="σ(x)",
            template="plotly_white"
        )
        return fig


    @reactive.effect
    @reactive.event(input.lc_make)
    @user_action
    def _lc_make():
        set_seed(input.lc_seed())
        count = int(number(input.lc_n(), "Samples", minimum=10, maximum=50_000, integer=True))
        threshold = number(input.lc_threshold(), "Threshold", minimum=0, maximum=1)
        noise = number(input.lc_noise(), "Label noise", minimum=0, maximum=2)
        df = get_dataset_logistic(count, threshold=threshold, variance=noise)
        lc_df.set(df)
        lc_coeffs.set(None)
        lc_acc.set(None)
        gd_history.set(None)

    @output
    @render_plotly
    def lc_plot():
        df = lc_df.get()
        fig = go.Figure()

        if df.empty:
            fig.add_annotation(
                text="Click 'Generate data'",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig

        x_col = df.columns[0]
        y_col = df.columns[1]

        # Colors for the points: red and blue
        colors = ['red' if val == 0 else 'blue' for val in df[y_col]]

        # Always show the data points (y ∈ {0,1})
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df[y_col],
                mode="markers",
                name="Data (classes)",
                marker=dict(
                    color=colors,
                    showscale=False
                )
            )
        )

        fig.update_layout(
            xaxis_title=x_col,
            yaxis_title=y_col,
            template="plotly_white",
            yaxis=dict(range=[-0.1, 1.1])
        )
        return fig



    @output
    @render.text
    def lc_coeffs_txt():
        coeffs = lc_coeffs.get()
        if coeffs is None:
            return "(No coefficients yet — click 'Train linear classifier')"
        return json.dumps({"coefficients": coeffs}, indent=2)

    @output
    @render.text
    def lc_metrics():
        acc = lc_acc.get()
        if acc is None:
            return ""
        return f"Training accuracy: {acc*100:.1f}%"


    @output
    @render_plotly
    def logistic_loss_landscape():
        return plot_loss_landscape(
            loss_logistic, lc_df.get(),
            parameter_grid(input.logistic_loss_d(), input.logistic_loss_grid()),
            parameter_grid(input.logistic_loss_k(), input.logistic_loss_grid()),
            grad_fn=loss_grad_logistic if input.show_gradient() else None,
            title="Logistic loss landscape (binary cross-entropy)",
            show_3d=input.logistic_loss_3d(),
        )

    @output
    @render_plotly
    def logistic_fitted_model_custom():
        return plot_demo_model(lc_df.get(), input.logistic_custom_d(), input.logistic_custom_k(),
                               logistic=True, title="Custom logistic model")

    @reactive.effect
    @reactive.event(input.do_gradient)
    def _run_gradient_descent():
        df = lc_df.get()
        if df.empty:
            ui.notification_show("Generate data before running gradient descent.", type="warning")
            return
        try:
            raw_steps = float(input.sgd_iterations())
            if not np.isfinite(raw_steps) or not raw_steps.is_integer():
                raise ValueError("Iterations must be a positive whole number.")
            history = run_logistic_gradient_descent(
                df, float(input.sgd_start_d()), float(input.sgd_start_k()), int(raw_steps),
                float(input.sgd_learning_rate()), float(input.sgd_momentum()),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            gd_history.set(None)
            ui.notification_show(str(exc), type="error")
            return
        gd_history.set(history)

    @output
    @render.text
    def sgd_result():
        history = gd_history.get()
        if history is None:
            return "Generate data, then click 'Run Gradient Descent'."
        trajectory, losses = history
        d0, k0 = trajectory[0]
        d, k = trajectory[-1]
        df = lc_df.get()
        predictions = (model_logistic(df.x.to_numpy(), d, k) >= 0.5).astype(int)
        accuracy = float(np.mean(predictions == df.y.to_numpy()))
        return (f"Initial: d={d0:.3f}, k={k0:.3f}, loss={losses[0]:.3f}\n"
                f"Final:   d={d:.3f}, k={k:.3f}, loss={losses[-1]:.3f}, "
                f"accuracy={accuracy * 100:.1f}%")

    def fitted_logistic_accuracy():
        history = gd_history.get()
        df = lc_df.get()
        if history is None or df.empty:
            return None
        d, k = history[0][-1]
        predictions = (model_logistic(df.x.to_numpy(), d, k) >= 0.5).astype(int)
        return float(np.mean(predictions == df.y.to_numpy()))

    @output
    @render_plotly
    def logistic_gradient():
        history = gd_history.get()
        if history is None:
            return _empty_demo_plot("Run Gradient Descent first")
        trajectory, _ = history
        d_values = np.linspace(min(-10, trajectory[:, 0].min() - 1), max(10, trajectory[:, 0].max() + 1), 101)
        k_values = np.linspace(min(-10, trajectory[:, 1].min() - 1), max(10, trajectory[:, 1].max() + 1), 101)
        d, k = trajectory[-1]
        return plot_loss_landscape(loss_logistic, lc_df.get(), d_values, k_values, history=history,
                                   show_3d=input.logistic_gradient_3d(),
                                   title=f"Gradient descent: final d = {d:.3f}, k = {k:.3f}")

    @output
    @render.text
    def logistic_fitted_accuracy():
        accuracy = fitted_logistic_accuracy()
        if accuracy is None:
            return "Run Gradient Descent to fit the model and calculate its accuracy."
        return f"Training accuracy: {accuracy * 100:.1f}%"

    @output
    @render_plotly
    def logistic_fitted_model():
        history = gd_history.get()
        if history is None:
            return _empty_demo_plot("Run Gradient Descent first")
        d, k = history[0][-1]
        return plot_demo_model(lc_df.get(), d, k, logistic=True, title="Logistic model fitted with GD")

    # -------------------- Logistic Regression 2D -----------------------------
    lc_df_2d = reactive.Value(pd.DataFrame())
    lc_class_names = reactive.Value[list[str]]([])
    lc_coeffs_2d = reactive.Value[Coefficients | None](None)
    lc_acc_2d_test = reactive.Value[float | None](None)
    lc_acc_2d_train = reactive.Value[float | None](None)
    lc_df_2d_train = reactive.Value(pd.DataFrame())
    lc_df_2d_test = reactive.Value(pd.DataFrame())

    @reactive.effect
    @reactive.event(input.lc_make_2d)
    @user_action
    def _lc_make_2d():
        if input.lc_source_2d() == "Example data":
            rng = np.random.default_rng(int(input.lc_seed_2d()))
            first = rng.normal(loc=(-1.0, -0.7), scale=(0.9, 0.8), size=(100, 2))
            second = rng.normal(loc=(1.0, 0.7), scale=(0.9, 0.8), size=(100, 2))
            df = pd.DataFrame(np.vstack((first, second)), columns=["x1", "x2"])
            df["y"] = np.repeat([0, 1], 100)
        else:
            file = input.lc_file_2d()
            if not file:
                raise ValueError("Choose a CSV file before loading data.")
            path = file[0]["datapath"]
            df = get_dataset_from_csv(
                str(path), delimiter=",", ignore_header=bool(input.lc_ignore_header_2d())
            )
            if df.iloc[:, -1].nunique() != 2:
                raise ValueError("Unit 4 logistic regression requires exactly two classes.")
        codes, labels = pd.factorize(df.iloc[:, -1], sort=True)
        df[df.columns[-1]] = codes
        lc_class_names.set([str(label) for label in labels])
        lc_df_2d.set(df)
        lc_coeffs_2d.set(None)
        lc_acc_2d_train.set(None)
        lc_acc_2d_test.set(None)

    @reactive.effect
    @reactive.event(input.lc_train_2d)
    @user_action
    def _lc_train_2d():
        df = lc_df_2d.get()
        if df.empty:
            raise ValueError("Generate or load data before training the classifier.")
        epochs, learning_rate, momentum = training_parameters(input.lc_epochs_2d(), input.lc_lr_2d(), input.lc_mom_2d())
        frac = number(input.lc_split_2d(), "Train fraction", minimum=0.1, maximum=0.9)
        n_train = max(1, min(len(df) - 1, int(len(df) * frac)))
        set_seed(input.lc_seed_2d())
        df_train = df.sample(n=n_train)#, random_state=int(input.lc_seed_2d()))
        df_test = df.drop(df_train.index)
        lc_df_2d_train.set(df_train)
        lc_df_2d_test.set(df_test)
        coeffs = minimize_bce(df_train, iterations=epochs,
                              learning_rate=learning_rate, momentum=momentum)
        lc_coeffs_2d.set(coeffs)
        # Evaluate on test set
        X_test = df_test[df_test.columns[:-1]]
        y_test = df_test[df_test.columns[-1]].to_numpy()
        y_hat = predict_binary(X_test, coeffs)
        lc_acc_2d_test.set(float(np.mean(y_hat == y_test)))
        # Evaluate on train set
        X_train = df_train[df_train.columns[:-1]]
        y_train = df_train[df_train.columns[-1]].to_numpy()
        y_hat_train = predict_binary(X_train, coeffs)
        lc_acc_2d_train.set(float(np.mean(y_hat_train == y_train)))

    
    @output
    @render_plotly
    def lc_plot_2d():
        df = lc_df_2d.get()
        if df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="Generate or load data to begin",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig

        x_col = df.columns[0]
        y_col = df.columns[1]
        
        labels = lc_class_names.get()
        class_labels = df.iloc[:, -1].map(dict(enumerate(labels)))
        palette = px.colors.qualitative.Plotly
        class_colors = {label: palette[index % len(palette)] for index, label in enumerate(labels)}
        fig = px.scatter(df, x=x_col, y=y_col, color=class_labels,
                         color_discrete_map=class_colors,
                         labels={"color": "Class"}, title="Ground truth (classes)")
        fig.update_layout(template="plotly_white")
        return fig


    @output
    @render_plotly
    def lc_plot_prect_2d():
        df = lc_df_2d.get()
        if df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="Generate or load data to begin",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            # no background color
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)")
            return fig
        
        coeffs = lc_coeffs_2d.get()
        fig = go.Figure()
        if coeffs is None:
            fig.add_annotation(
                text="Train the classifier to see predictions",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig
        

        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Predictions on training set", "Predictions on test set")
        )

        

        

        dataset_train = lc_df_2d_train.get()
        dataset_test = lc_df_2d_test.get()

        x_col = df.columns[0]
        y_col = df.columns[1]

        # Match the ground-truth colours, even when a split omits some classes.
        palette = px.colors.qualitative.Plotly
        class_colors = {index: palette[index % len(palette)] for index in range(len(lc_class_names.get()))}

        # ---------- TRAIN ----------
        if not dataset_train.empty:
            preds_train = predict_binary(dataset_train.iloc[:, :-1], coeffs)
            unique_classes = np.unique(preds_train)

            for idx_cls, cls in enumerate(unique_classes):
                mask = preds_train == cls
                color = class_colors.get(int(cls), palette[idx_cls % len(palette)])

                fig.add_trace(
                    go.Scatter(
                        x=dataset_train.loc[mask, x_col],
                        y=dataset_train.loc[mask, y_col],
                        mode="markers",
                        marker=dict(color=color),
                        name=f"Class {lc_class_names.get()[int(cls)]} (train)",
                        showlegend=True,
                    ),
                    row=1, col=1
                )

        # ---------- TEST ----------
        if not dataset_test.empty:
            preds_test = predict_binary(dataset_test.iloc[:, :-1], coeffs)
            unique_classes = np.unique(preds_test)

            for idx_cls, cls in enumerate(unique_classes):
                mask = preds_test == cls
                color = class_colors.get(int(cls), palette[idx_cls % len(palette)])

                # avoid duplicate legend labels: only show in train subplot
                fig.add_trace(
                    go.Scatter(
                        x=dataset_test.loc[mask, x_col],
                        y=dataset_test.loc[mask, y_col],
                        mode="markers",
                        marker=dict(color=color),
                        name=f"Class {lc_class_names.get()[int(cls)]} (test)",
                        showlegend=True,
                    ),
                    row=1, col=2
                )

        fig.update_xaxes(title_text=x_col, row=1, col=1)
        fig.update_yaxes(title_text=y_col, row=1, col=1)
        fig.update_xaxes(title_text=x_col, row=1, col=2)
        fig.update_yaxes(title_text=y_col, row=1, col=2)

        fig.update_layout(
            template="plotly_white",
            legend_title_text="Predicted class",
        )
        return fig


    
    @output
    @render.text
    def lc_coeffs_txt_2d():
        coeffs = lc_coeffs_2d.get()
        if coeffs is None:
            return "(No coefficients yet — click 'Train classifier')"
        return json.dumps({"coefficients": coeffs}, indent=2)
    
    @output
    @render.text
    def lc_metrics_2d():
        acc = lc_acc_2d_test.get()
        acc_train = lc_acc_2d_train.get()
        if acc is None or acc_train is None:
            return ""
        return f"Test accuracy: {acc*100:.1f}%, Train accuracy: {acc_train*100:.1f}%"




    # -------------------- MNIST / Fashion — Linear Classifier ----------------

    mn_coeffs = reactive.Value[Coefficients | None](None)
    mn_accuracy = reactive.Value[float | None](None)
    mn_samples = reactive.Value[tuple[np.ndarray, np.ndarray, np.ndarray] | None](None)  # (images, true, pred)
    mn_cm_mat = reactive.Value[np.ndarray | None](None)

    mn_status = reactive.Value("Ready to train.")
    mn_mis = reactive.Value[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None](None)
    mn_evaluated = reactive.Value(False)

    def _clear_mn_evaluation():
        mn_accuracy.set(None)
        mn_samples.set(None)
        mn_cm_mat.set(None)
        mn_mis.set(None)
        mn_evaluated.set(False)

    @output
    @render.text
    def mn_status_text():
        return mn_status.get()

    def _get_loaders():
        batch = int(number(input.mn_batch(), "Batch size", minimum=8, maximum=1024, integer=True))
        seed = int(number(input.mn_seed(), "Seed", minimum=0, maximum=2**32 - 1, integer=True))
        if input.mn_ds() == "mnist":
            train, test = get_dataset_mnist(
                batch_size=batch,
                horizontal_flip_p=float(input.mn_hflip()),
                invert=bool(input.mn_invert()),
                seed=seed,
            )
        else:
            train, test = get_dataset_fashionmnist(
                batch_size=batch,
                horizontal_flip_p=float(input.mn_hflip()),
                invert=bool(input.mn_invert()),
                seed=seed,
            )
        classes = (0, 1) if input.mn_ds() == "mnist" else (0, 9)
        train_binary = BinaryDataset(train.dataset, classes)
        test_binary = BinaryDataset(test.dataset, classes)
        generator = torch.Generator().manual_seed(seed)
        return (DataLoader(train_binary, batch_size=batch, shuffle=True, generator=generator, num_workers=0),
                DataLoader(test_binary, batch_size=batch, shuffle=False, num_workers=0))

    @reactive.effect
    @reactive.event(input.mn_train)
    @user_action
    async def _mn_train():
        epochs, learning_rate, momentum = training_parameters(input.mn_epochs(), input.mn_lr(), input.mn_mom())
        mn_coeffs.set(None)
        _clear_mn_evaluation()
        mn_status.set("Training…")
        try:
            with ui.Progress(min=0, max=1, session=session) as progress:
                progress.set(0, message="Training linear classifier", detail="Loading dataset…")
                await asyncio.sleep(0)
                train_loader, _ = _get_loaders()
                classifier = nn.Linear(28 * 28, 1)
                model = nn.Sequential(nn.Flatten(), classifier)
                optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
                loss_fn = nn.BCEWithLogitsLoss()
                total = epochs * len(train_loader)
                if total == 0:
                    raise ValueError("The training dataset is empty.")
                loss_sum, count = 0.0, 0
                last_update = 0.0
                for ep in range(epochs):
                    loss_sum = 0.0
                    count = 0
                    for batch_index, (xb, yb) in enumerate(train_loader, start=1):
                        optimizer.zero_grad()
                        loss = loss_fn(model(xb), yb.float().reshape(-1, 1))
                        if not torch.isfinite(loss):
                            raise ValueError("Training diverged. Reduce the learning rate and try again.")
                        loss.backward()
                        optimizer.step()
                        loss_sum += float(loss.detach()) * len(yb)
                        count += len(yb)
                        done = ep * len(train_loader) + batch_index
                        now = time.monotonic()
                        if now - last_update >= 0.1 or batch_index == len(train_loader):
                            progress.set(done / total, message="Training linear classifier",
                                         detail=f"Epoch {ep + 1}/{epochs} · batch {batch_index}/{len(train_loader)} · loss {loss_sum / count:.4f}")
                            last_update = now
                            # Let Shiny deliver progress messages while the computation runs.
                            await asyncio.sleep(0)
                b = float(classifier.bias.detach()[0])
                weights = classifier.weight.detach()[0].numpy()
                mn_coeffs.set(((b, *weights.tolist()),))
                name = "MNIST (0 vs 1)" if input.mn_ds() == "mnist" else "Fashion-MNIST (T-shirt vs ankle boot)"
                mn_status.set(f"Training complete: {name}, {epochs} epoch(s), final loss {loss_sum / count:.4f}.")
        except (ValueError, OSError, RuntimeError, OverflowError):
            mn_status.set("Training failed. Check the error message and try again.")
            raise

    @reactive.effect
    @reactive.event(input.mn_eval)
    @user_action
    async def _mn_eval():
        coeffs = mn_coeffs.get()
        if coeffs is None:
            raise ValueError("Train the model before evaluating it.")
        _clear_mn_evaluation()
        set_seed(int(input.mn_seed()))
        _, test = _get_loaders()

        b, *weights = coeffs[0]
        weights = np.asarray(weights)

        all_preds = []
        all_targets = []

        shown_count = 0
        shown_imgs = []
        shown_true = []
        shown_pred = []

        mis_imgs = []
        mis_true = []
        mis_pred = []
        mis_probs = []

        for xb, yb in test:
            # xb: (batch, 1, 28, 28), yb: (batch,)
            x_np = xb.view(xb.shape[0], -1).numpy()      # (batch, D)
            y_np = yb.numpy()

            probability_one = expit(x_np @ weights + b)
            probs = np.column_stack((1.0 - probability_one, probability_one))
            preds = (probability_one >= 0.5).astype(int)

            all_preds.append(preds)
            all_targets.append(y_np)

            # Collect up to 9 examples for the existing mn_examples plot
            if shown_count < 9:
                take = min(9 - shown_count, xb.shape[0])
                shown_count += take
                shown_imgs.append(xb[:take].numpy())
                shown_true.append(y_np[:take])
                shown_pred.append(preds[:take])

            # Collect up to 10 misclassified examples for the table
            if len(mis_imgs) < 10:
                mis_mask = preds != y_np
                mis_indices = np.where(mis_mask)[0]
                for idx in mis_indices:
                    mis_imgs.append(xb[idx].numpy())         # (1, 28, 28)
                    mis_true.append(int(y_np[idx]))
                    mis_pred.append(int(preds[idx]))
                    mis_probs.append(probs[idx].copy())
                    if len(mis_imgs) >= 10:
                        break

        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        acc = float(np.mean(all_preds == all_targets))
        mn_accuracy.set(acc)

        # Existing 3x3 sample grid
        if shown_imgs:
            imgs = np.concatenate(shown_imgs, axis=0)
            tr = np.concatenate(shown_true, axis=0)
            pr = np.concatenate(shown_pred, axis=0)
            mn_samples.set((imgs[:9], tr[:9], pr[:9]))

        # Store misclassified examples (if any)
        if mis_imgs:
            imgs_arr = np.stack(mis_imgs, axis=0)             # (n, 1, 28, 28)
            true_arr = np.array(mis_true)
            pred_arr = np.array(mis_pred)
            probs_arr = np.stack(mis_probs, axis=0)           # (n, K)
            mn_mis.set((imgs_arr, true_arr, pred_arr, probs_arr))
        else:
            mn_mis.set(None)

        from sklearn.metrics import confusion_matrix
        mn_cm_mat.set(confusion_matrix(all_targets, all_preds, labels=[0, 1]))
        mn_evaluated.set(True)

    @output
    @render.ui
    def mn_mis_table():
        data = mn_mis.get()
        if data is None:
            return ui.p("No misclassifications in this evaluation." if mn_evaluated.get()
                        else "Train and evaluate the model first.")

        imgs, y_true, y_pred, probs = data
        import base64
        from io import BytesIO

        # --- Label names depending on dataset ---
        class_names = ["0", "1"] if input.mn_ds() == "mnist" else ["T-shirt/top", "Ankle boot"]

        num_rows = imgs.shape[0]
        num_classes = probs.shape[1]

        # ---- TABLE HEADER ----
        header = ui.tags.tr(
            ui.tags.th("Image"),
            ui.tags.th("True label"),
            ui.tags.th("Predicted"),
            *[ui.tags.th(name) for name in class_names]
        )

        rows = []

        # ---- TABLE BODY ----
        for i in range(num_rows):
            img_2d = imgs[i, 0]  # (28, 28)
            true_idx = int(y_true[i])
            pred_idx = int(y_pred[i])

            # Convert image to base64
            buf = BytesIO()
            pixels = np.clip((img_2d * .3081 + .1307) * 255, 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(buf, format="PNG")
            buf.seek(0)
            b64 = base64.b64encode(buf.read()).decode("ascii")
            img_tag = ui.tags.img(
                src=f"data:image/png;base64,{b64}",
                style="width:48px; height:48px;"
            )

            # Probability cells with highlighting:
            #  - predicted class: table-primary
            #  - true class:      table-success
            prob_cells = []
            for k in range(num_classes):
                cell_text = f"{probs[i, k]:.3f}"
                classes = []
                if k == pred_idx:
                    classes.append("table-primary")
                if k == true_idx:
                    classes.append("table-success")
                prob_cells.append(
                    ui.tags.td(cell_text, class_=" ".join(classes))
                )

            row = ui.tags.tr(
                ui.tags.td(img_tag),
                ui.tags.td({"class": "table-success"}, class_names[true_idx]),
                ui.tags.td({"class": "table-primary"}, class_names[pred_idx]),
                *prob_cells
            )
            rows.append(row)

        # Small legend explaining colors
        legend = ui.div(
            {"class": "mb-2"},
            ui.tags.span({"class": "badge bg-primary me-2"}, "Predicted class"),
            ui.tags.span({"class": "badge bg-success"}, "True class"),
        )

        table = ui.tags.table(
            {"class": "table table-sm table-bordered align-middle"},
            ui.tags.thead(header),
            ui.tags.tbody(*rows)
        )

        return ui.div(legend, table)


    @output
    @render.text
    def mn_acc():
        acc = mn_accuracy.get()
        if acc is None:
            return ""
        name = "MNIST (0 vs 1)" if input.mn_ds() == "mnist" else "Fashion-MNIST (T-shirt vs ankle boot)"
        return f"Test accuracy on {name}: {acc*100:.2f}%"

    @output
    @render_plotly
    def mn_examples():
        data = mn_samples.get()
        if data is None:
            return _empty_demo_plot("Click 'Train' and then 'Evaluate'")

        imgs, y_true, y_pred = data

        # ----- Label names depending on dataset -----
        class_names = ["0", "1"] if input.mn_ds() == "mnist" else ["T-shirt/top", "Ankle boot"]

        labels = [f"pred {class_names[int(pred)]} / true {class_names[int(true)]}"
                  for true, pred in zip(y_true, y_pred)]
        return plot_image_grid(imgs, labels)

    
    
    @output
    @render_plotly
    def mn_cm():
        cm = mn_cm_mat.get()
        fig = go.Figure()

        if cm is None:
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig

        labels = list(range(cm.shape[0]))

        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale="Blues",
                showscale=True,
                text=cm,
                texttemplate="%{text}",
                textfont=dict(size=10)
            )
        )
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="True",
            template="plotly_white"
        )
        fig.update_yaxes(autorange="reversed")  # to match matrix-style layout
        return fig


    @output
    @render_plotly
    def mnist_samples():
        # Load MNIST once
        train_loader, _ = get_dataset_mnist(
            batch_size=9,
            horizontal_flip_p=0.0,
            invert=False,
            seed=42,
        )

        # Get first batch (9 images)
        binary_loader = DataLoader(BinaryDataset(train_loader.dataset, (0, 1)), batch_size=9, shuffle=True)
        imgs, labels = next(iter(binary_loader))
        imgs = imgs.numpy()

        return plot_image_grid(imgs, [f"Digit: {int(label)}" for label in labels])


    @output
    @render_plotly
    def fashionmnist_samples():
        train_loader, _ = get_dataset_fashionmnist(
            batch_size=9,
            horizontal_flip_p=0.0,
            invert=False,
            seed=42,
        )

        binary_loader = DataLoader(BinaryDataset(train_loader.dataset, (0, 9)), batch_size=9, shuffle=True)
        imgs, labels = next(iter(binary_loader))
        imgs = imgs.numpy()

        # Class names for display
        fashion_labels = ["T-shirt/top", "Ankle boot"]

        return plot_image_grid(imgs, [fashion_labels[int(label)] for label in labels])

    @reactive.effect
    @reactive.event(input.pr_choice, input.pr_seed, input.pr_n, input.pr_var, input.pr_true_c)
    def _pr_reset_on_choice_change():
        # Clear data and fitted model when switching between Custom/Random/Classes
        pr_df.set(pd.DataFrame())
        pr_coeffs.set(None)
        pr_true_coefficients.set(None)

    @reactive.effect
    @reactive.event(input.mn_ds, input.mn_seed)
    def _mn_reset_on_dataset_change():
        mn_coeffs.set(None)
        _clear_mn_evaluation()
        mn_status.set("Ready to train.")

    @reactive.effect
    @reactive.event(input.mn_invert, input.mn_hflip)
    def _mn_reset_on_evaluation_change():
        _clear_mn_evaluation()

    # --- Reset 1D logistic when settings change -----------------------------

    # Data-related settings: changing these conceptually changes the dataset
    @reactive.effect
    @reactive.event(input.lc_seed, input.lc_n, input.lc_noise, input.lc_threshold)
    def _lc_reset_data_on_change():
        # Clear data + model so plot goes back to "Click 'Generate data'"
        lc_df.set(pd.DataFrame())
        lc_coeffs.set(None)
        lc_acc.set(None)
        gd_history.set(None)

    # --- Reset 2D logistic when settings change -----------------------------

    # Changing data-related settings: new seed, header handling, or a new file
    @reactive.effect
    @reactive.event(input.lc_source_2d, input.lc_ignore_header_2d, input.lc_file_2d)
    def _lc2d_reset_on_data_change():
        lc_coeffs_2d.set(None)
        lc_acc_2d_train.set(None)
        lc_acc_2d_test.set(None)
        lc_df_2d_train.set(pd.DataFrame())
        lc_df_2d_test.set(pd.DataFrame())
        lc_df_2d.set(pd.DataFrame())
        lc_class_names.set([])

    # Changing training / split settings: model / split no longer valid
    @reactive.effect
    @reactive.event(input.lc_seed_2d, input.lc_split_2d, input.lc_epochs_2d, input.lc_lr_2d, input.lc_mom_2d)
    def _lc2d_reset_on_training_change():
        lc_coeffs_2d.set(None)
        lc_acc_2d_train.set(None)
        lc_acc_2d_test.set(None)
        lc_df_2d_train.set(pd.DataFrame())
        lc_df_2d_test.set(pd.DataFrame())


app = App(app_ui, server)


if __name__ == "__main__":
    app.run()
