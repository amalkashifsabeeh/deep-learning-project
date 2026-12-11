# What Happens When Half an Image Is Missing?

For my final Deep Learning project, I wanted to explore how much information a neural network actually needs to reconstruct an image. If we remove parts of an image, can the model still figure out what was originally there? Does it matter how much information we remove, or does it matter more which information we remove?

To investigate this, I trained a convolutional autoencoder to reconstruct corrupted Fashion-MNIST images. I experimented with different amounts and types of missing information, looked at where the model succeeded and failed, and tested whether changing its architecture could improve reconstruction.

What I found particularly interesting was that the model could perform really well on clothing images but struggle with other images, even though the reconstruction task itself remained the same.

GitHub repository: [Code, tests, trained weights and interactive demo](https://github.com/amalkashifsabeeh/deep-learning-project)

Demo recording: [Watch on Loom](https://www.loom.com/share/7dcc8c4e09ac470b972f1083d9768f37)

Contents: [Main findings](#the-main-findings) · [Setup](#1-experimental-setup) · [Is it learning?](#2-is-the-model-actually-learning) · [Shape of the missing part](#3-does-the-shape-of-the-missing-information-matter) · [Failures and new test sets](#4-understanding-where-the-model-fails) · [Architecture](#5-does-changing-the-architecture-help) · [Course concepts](#6-connecting-the-project-to-what-we-learned-in-deep-learning) · [What did not work](#7-what-did-not-work-and-what-i-would-do-differently) · [Final thoughts](#8-final-thoughts) · [Reproduce](#9-reproducing-the-experiments)

## The main findings

The model I built is relatively small, with approximately 179,000 parameters, and takes under two minutes to train on a CPU in my experimental setup. However, the experiments revealed quite a lot about how neural networks learn representations and what happens when those representations are applied outside their training distribution.

There were four main questions I wanted to answer:

1. Does the shape of the missing region matter as much as the amount missing? At around 50% missing, the model performed considerably better when the missing pixels were scattered randomly than when they formed one large rectangle.

2. Does increasing the bottleneck size improve reconstruction? Increasing the bottleneck from 4 to 64 dimensions helped, but increasing it further to 256 did not improve performance under the same training setup.

3. Do skip connections improve reconstruction? It depends on the type of missing information. They helped considerably with randomly scattered pixels but made little difference for larger blocks.

4. Can the model generalise to other images? It generalised well to previously unused Fashion-MNIST test images, but performed poorly on handwritten digits, natural photographs and faces.

The following table summarises some of the main results at approximately 50% missing. I use Peak Signal-to-Noise Ratio (PSNR), measured in decibels (dB), where a higher value indicates a better reconstruction.

| Method | One rectangle | Four blocks | Random pixels |
|---|---:|---:|---:|
| Average training image | 10.3 | 10.5 | 11.0 |
| Classical Telea inpainting | 11.0 | 13.1 | 15.7 |
| My autoencoder | 16.3 | 18.2 | 20.2 |
| Autoencoder with skip connections (U-Net) | 16.1 | 18.1 | 20.8 |

![Reconstruction quality as the percentage of missing pixels increases for each mask type.](results/degradation_psnr_hole.png)

*Figure: Reconstruction quality as the percentage of missing pixels increases for each mask type.*

The main autoencoder results in this table are from seed 0, while the U-Net results are averaged across three seeds. The corresponding averages across three seeds for the original autoencoder are 16.3, 18.1 and 20.1 dB, so the results are very similar.

## 1. Experimental setup

### The dataset

I used [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), a dataset containing 60,000 training images and 10,000 test images across ten categories of clothing.

Each image is grayscale and has a resolution of 28 × 28 pixels. I chose this dataset because it is small enough to experiment with on a CPU but still contains enough variation in shapes, textures and clothing types to make reconstruction interesting.

I used 55,000 images for training and held out the remaining 5,000 training images for validation. For my initial evaluation, I used the first 2,000 images from the separate test set. Later, I evaluated the models on the remaining 8,000 test images as an additional generalisation check.

### Different ways of removing information

Rather than only changing how much of an image was missing, I also wanted to change how that missing information was distributed.

I created three types of masks:

| Mask type | Description | Why I chose it |
|---|---|---|
| One rectangle | A rectangular region at a random location, with a varying aspect ratio. | Represents a situation where something covers a continuous part of an image. |
| Random pixels | Individual pixels removed randomly throughout the image. | Preserves some surrounding information near many of the missing pixels. |
| Four blocks | Four square regions distributed across the image. | Removes larger regions without concentrating everything in one location. |

What makes these masks interesting is that two images can have almost exactly the same percentage of missing pixels but provide the model with very different amounts of useful local context.

During training, I randomly sampled the percentage of missing pixels between 10% and 70%. New masks were generated throughout training so the model would not simply learn to reconstruct a fixed set of corrupted images.

I trained a separate model for each mask type, with each model learning to handle the full range of missing percentages.

### The model architecture

I used a convolutional autoencoder consisting of an encoder, a bottleneck and a decoder.

The model receives two input channels:

- The corrupted image, with the missing pixels replaced by zeros.
- A binary mask indicating which pixels are missing.

The second channel is important because Fashion-MNIST images naturally contain black pixels. Without the mask, the model would not necessarily know whether a black pixel was originally black or whether I had removed it.

The encoder uses three strided convolutional layers to gradually reduce the spatial dimensions of the input from 28 × 28 to 14 × 14, then 7 × 7, and finally 4 × 4.

The resulting feature maps are flattened and compressed into a 64-dimensional latent vector.

This is the bottleneck of the autoencoder. Essentially, the model has to compress everything it considers useful about the corrupted image into just 64 numbers.

The decoder then uses this representation to reconstruct the image through transposed convolutions. I use a sigmoid activation at the output because the pixel values are normalised between 0 and 1.

### The loss function

Since my goal was to reconstruct missing information, I did not want the model to focus equally on every pixel.

Instead, I used a loss function consisting of two parts:

Loss = MSE on missing pixels + 0.1 × MSE on visible pixels

The first term makes reconstruction of the missing region the main objective. The second term gives the model a smaller incentive to reconstruct the visible parts correctly as well.

I used Mean Squared Error (MSE) because it provides a straightforward way of measuring the difference between the reconstructed pixels and their original values.

### Evaluating the model fairly

One thing I had to be careful about was how I evaluated reconstruction quality.

After the model generates its reconstruction, I paste the original visible pixels back into the output. This ensures that the model does not unnecessarily change information that was already available.

However, if I then evaluated the entire image, the results would be misleading. A large proportion of the image would be perfectly reconstructed simply because those pixels were copied from the original image.

For this reason, my main results are based on PSNR calculated only on the missing pixels.

I also evaluate every method using exactly the same test images and masks. This makes the comparisons fairer because one method does not receive an easier set of corrupted images than another.

### Baselines

To understand whether the autoencoder was actually learning something useful, I compared it against three simpler approaches:

- Visible-pixel mean: Fill the missing region with the average value of the visible pixels.
- Average training image: Fill the missing region using the pixel-wise average of all training images.
- Telea inpainting: A classical inpainting algorithm available through OpenCV that reconstructs missing regions using nearby pixel information.

These baselines are important because a neural network producing a reasonable looking image does not necessarily mean that deep learning was needed to solve the problem.

I wanted to see whether learning representations from the training data provided an actual advantage over simpler approaches.

## 2. Is the model actually learning?

Before interpreting the reconstruction results, I first looked at the training and validation loss curves.

![Training and validation loss for the rectangle mask autoencoder.](runs/rect/loss_curve.png)

*Figure: Training and validation loss for the rectangle mask autoencoder.*

The training and validation losses remain quite close throughout training. This suggests that there is no obvious sign of substantial overfitting in this experiment.

However, both losses are still gradually decreasing at epoch 12. This suggests that the model might benefit from additional training, which becomes important when interpreting some of the later architecture experiments.

I deliberately kept the training schedule short so that I could run multiple experiments without needing a GPU.

I also implemented 19 sanity checks and a pytest test suite to make sure that the results were not being caused by mistakes in the implementation.

One of the most important checks was ensuring that the model could not access the original values of the missing pixels. I changed the values inside the masked region and checked that the model's output remained unchanged.

This confirmed that the model was not accidentally receiving information about the answer.

Another check involved deliberately overfitting the model to a single batch. Although overfitting is normally something we want to avoid, being able to memorise a small batch is a useful debugging technique. If the model cannot do this, there might be a problem with the loss function, gradient computation or training pipeline.

## 3. Does the shape of the missing information matter?

This was the main question behind the project, and the results were more interesting than I initially expected.

### The autoencoder outperformed all three baselines

Across all 12 combinations of mask type and missing percentage, the autoencoder trained on the corresponding mask performed better than every baseline.

At approximately 50% missing, the results were:

| Mask type | Autoencoder | Telea |
|---|---:|---:|
| One rectangle | 16.3 dB | 11.0 dB |
| Four blocks | 18.2 dB | 13.1 dB |
| Random pixels | 20.2 dB | 15.7 dB |

This suggests that the model learned useful information about the structure of clothing images rather than simply copying or averaging nearby pixels.

### There was no sudden breaking point

Initially, I expected there to be some threshold at which the model would suddenly stop being able to reconstruct the image.

For example, I thought that after removing around half of the image, the reconstruction quality might drop significantly.

That was not what I observed.

For rectangle masks, the PSNR decreased from approximately 19.6 dB at 10% missing to 17.4 dB at 25%, then to 16.3 dB at 50% and finally 15.2 dB at around 69%.

The reconstruction quality gradually decreased rather than suddenly collapsing.

This does not mean that such a breaking point does not exist. It just means that I did not observe one within the range of missing percentages I tested.

### The same amount of missing information can produce very different results

The most interesting finding for me was the difference between the mask types.

At approximately 50% missing, the models consistently performed in the following order:

Random pixels > Four blocks > One rectangle

This ordering held across all three training seeds.

The difference between random pixels and a rectangle was approximately 4 dB, which was considerably larger than the variation between training runs.

Increasing the missing percentage from 10% to around 70% caused a decrease of approximately 1.8 dB for random masks and 4.5 dB for rectangle masks. Meanwhile, changing the mask type while keeping the missing percentage at around 50% produced a difference of up to 3.9 dB.

So, at least in these experiments, the location and arrangement of missing information can matter as much as the amount missing.

My explanation for this is that random masks preserve more local context. Even when many pixels are missing, there are often visible pixels nearby that give the model information about edges, shapes and textures.

With a large rectangle, an entire region is removed. The model cannot simply use nearby information to reconstruct everything inside that region. It has to rely more heavily on what it has learned about clothing in general.

This is an interpretation of the results rather than something I have directly established through a controlled experiment.

### Looking at the reconstructions

![Rectangle mask reconstructions at different percentages of missing information.](results/recon_rect.png)

*Figure: Rectangle mask reconstructions at different percentages of missing information.*

As more information is removed, there is an interesting change in the model's outputs.

When only a small portion is missing, the model generally reconstructs the original garment with some loss of detail.

When larger regions are removed, the model sometimes reconstructs something that looks like a plausible garment but is not necessarily the original one.

This distinction becomes particularly important when looking at the failure cases.

## 4. Understanding where the model fails

I did not want to only look at examples where the model performed well, because those examples would not tell me much about its limitations.

Instead, I looked at the eight worst performing test images for each mask type at approximately 50% missing.

### Rectangle masks: plausible but incorrect reconstructions

![The eight worst performing rectangle mask reconstructions.](results/failures_rect.png)

*Figure: The eight worst performing rectangle mask reconstructions.*

Something I found interesting was that the model did not necessarily fail by producing random noise.

In some cases, it produced a reconstruction that looked reasonable but was completely different from the original image. For example, a flat bag was reconstructed into something resembling a shoe, while a long sleeved garment was reconstructed without its sleeves.

The model had learned what clothing typically looks like, but when important information was removed, it sometimes relied too heavily on those learned patterns.

It was essentially making an educated guess based on what it had seen during training.

On 30 of the 2,000 rectangle mask test images, or 1.5%, the autoencoder actually performed worse than filling the missing region with the average training image.

I found this particularly interesting because it shows that a more sophisticated model can still produce worse results than a very simple baseline in individual cases.

### Random masks: losing texture

![The eight worst performing random pixel reconstructions.](results/failures_random.png)

*Figure: The eight worst performing random pixel reconstructions.*

The failure cases for randomly missing pixels looked quite different.

The model generally reconstructed the overall shape of the clothing correctly, but it struggled with fine details such as stripes, polka dots and knitted textures.

Instead of reconstructing these patterns accurately, it tended to produce smoother versions of the original images.

One possible explanation is that the 64-dimensional bottleneck cannot preserve all of the fine spatial details in the input. My later architecture experiments provide some evidence for this, although they do not prove that the bottleneck is the only cause.

Unlike rectangle masks, the autoencoder was not worse than the average training image baseline on any of the 2,000 random pixel or four block test images.

There is also an important limitation in the metrics themselves. MSE and PSNR can favour smooth predictions over sharp but slightly incorrect ones. A blurry reconstruction might receive a better numerical score than an image that looks more realistic but has some misplaced details.

Therefore, the results measure pixel level reconstruction quality rather than necessarily measuring how realistic the reconstructed images look.

### Generalisation across mask types

I also wanted to know whether a model trained on one type of missing information could reconstruct another type.

To investigate this, I evaluated each model on all three mask types instead of only evaluating it on the type it was trained on.

![Generalisation matrix showing the training mask against the testing mask at approximately 50% missing.](results/cross_mask_generalisation.png)

*Figure: Generalisation matrix showing the training mask against the testing mask at approximately 50% missing.*

The results showed that generalisation across mask types was quite limited and was not symmetrical.

For example, the model trained on random missing pixels achieved around 20.2 dB when tested on random masks, but only around 10.1 dB when tested on rectangle masks.

That is approximately the performance of the average training image baseline.

On the other hand, the model trained on four block masks achieved around 17.7 dB when tested on random masks. Although this was below the model specifically trained on random masks, it was still a relatively good result.

One possible explanation is that reconstructing larger missing regions encourages the model to learn more about the overall structure of the image, whereas reconstructing scattered pixels allows it to rely more on local information.

This experiment relates directly to distribution shift. Even though the dataset and task remained the same, changing the type of corruption was enough to significantly reduce the model's performance.

### What happens on completely different images?

After seeing the results across different mask types, I wanted to take the generalisation experiment further.

Had the model learned how to reconstruct missing information generally, or had it mainly learned how to reconstruct clothing?

To investigate this, I evaluated the frozen models on four additional test sets using new random masks and all three training seeds.

| Test set | Description |
|---|---|
| Unseen Fashion-MNIST | The remaining 8,000 test images that I had not previously evaluated. |
| MNIST | 2,000 images of handwritten digits. |
| Natural photo patches | 2,000 grayscale crops from 15 photographs and textures available through scikit-image, sampled at three scales. |
| Face images | 200 face crops from scikit-image's `lfw_subset`, resized to 28 × 28. |

Importantly, I did not fine-tune or retrain the models on any of these datasets. They had only been trained on Fashion-MNIST clothing images.

![Reconstruction performance across the five test sets at approximately 50% missing.](results/new_sets_psnr.png)

*Figure: Reconstruction performance across the five test sets at approximately 50% missing.*

| Dataset | Mask | Autoencoder | Telea | Visible mean | Average training image |
|---|---|---:|---:|---:|---:|
| Original Fashion-MNIST | Rectangle | 16.3 | 11.0 | 8.8 | 10.3 |
| | Random | 20.1 | 15.7 | 10.2 | 11.0 |
| | Blocks | 18.1 | 13.1 | 10.0 | 10.5 |
| Unseen Fashion-MNIST | Rectangle | 16.1 | 10.9 | 8.7 | 10.2 |
| | Random | 20.0 | 15.7 | 10.2 | 10.9 |
| | Blocks | 18.0 | 13.0 | 10.0 | 10.4 |
| MNIST digits | Rectangle | 8.7 | 9.1 | 8.6 | 8.4 |
| | Random | 15.0 | 15.0 | 10.9 | 9.9 |
| | Blocks | 11.8 | 12.4 | 11.1 | 9.6 |
| Natural photo patches | Rectangle | 17.9 | 23.8 | 22.5 | 12.2 |
| | Random | 18.9 | 27.4 | 22.4 | 10.7 |
| | Blocks | 18.7 | 25.0 | 22.5 | 11.5 |
| Face crops | Rectangle | 16.5 | 21.1 | 18.0 | 11.7 |
| | Random | 19.7 | 26.2 | 17.8 | 10.8 |
| | Blocks | 18.0 | 23.0 | 18.3 | 11.4 |

It is important not to directly compare PSNR values between different datasets. Some images are naturally easier to reconstruct using simple approaches because they contain smoother regions or less variation in pixel intensity.

Instead, I focus on how the methods compare within each dataset.

#### Generalisation within Fashion-MNIST

On the remaining 8,000 Fashion-MNIST images, the results were very similar to the original evaluation.

The scores were within about 0.2 dB of the original ones (usually a little lower, and in two settings at 10% missing slightly higher), the ordering of mask types remained the same, and the autoencoder continued to outperform Telea in all 12 experimental settings.

This gives me more confidence that the original 2,000 test images were not unusually easy and that the model learned patterns that generalised to other clothing images.

#### Generalisation outside Fashion-MNIST

The results on the other three datasets were very different.

| Dataset | Worse than Telea | Worse than visible pixel mean |
|---|---:|---:|
| MNIST digits | 11/12 | 1/12 |
| Natural photo patches | 12/12 | 12/12 |
| Face crops | 12/12 | 6/12 |

Across the three datasets, the autoencoder performed worse than Telea in 35 out of 36 experimental settings.

What surprised me most was that, on natural photo patches, the autoencoder consistently performed worse than simply filling the missing region with the average of the visible pixels.

![Reconstructions of natural photo patches using Telea, visible pixel mean and the autoencoder trained on clothing.](results/natural_samples_rect.png)

*Figure: Reconstructions of natural photo patches using Telea, visible pixel mean and the autoencoder trained on clothing.*

Looking at the actual outputs made this result easier to understand.

The autoencoder sometimes reconstructed darker regions and textures that would make sense in clothing images but did not make sense in the photographs it was given.

Telea, on the other hand, does not have any learned understanding of clothing or objects. It simply uses nearby pixel information, which can make it more effective when reconstructing smooth regions of unfamiliar images.

![Examples of handwritten digits reconstructed by the autoencoder trained on clothing and the baselines.](results/mnist_samples_rect.png)

*Figure: Examples of handwritten digits reconstructed by the autoencoder trained on clothing and the baselines.*

The face crops show the same thing. The autoencoder fills the hole with a flat grey patch, while Telea continues the shading around it, which is why Telea scores higher on faces.

![Face crops reconstructed by Telea, the visible pixel mean and the autoencoder trained on clothing](results/faces_samples_rect.png)

*Figure: Face crops with one rectangle missing, reconstructed by Telea, the visible pixel mean and the autoencoder trained on clothing.*

This was probably one of the most important findings of the project for me.

The model had learned useful representations of clothing, but that did not mean it had learned a universally applicable way of reconstructing images.

Within its training domain, those learned representations gave it a considerable advantage. Outside that domain, they sometimes became a disadvantage.

I did not train the model on natural photographs or mixed datasets, so I cannot determine how much of this failure is due to the training distribution and how much is due to the architecture itself.

## 5. Does changing the architecture help?

After my initial experiments, I had two main questions about the architecture.

Was the 64-dimensional bottleneck limiting how much information the model could preserve?

And could skip connections help the model reconstruct details that would otherwise be lost through compression?

### Changing the bottleneck size

I trained additional models with bottleneck sizes of 4, 16 and 256, which I compared against my original bottleneck size of 64.

I also implemented a version of the autoencoder based on the U-Net architecture, with skip connections between the encoder and decoder.

For each additional architecture, I trained three seeds for each of the three mask types. This resulted in 36 additional trained models, all using the same training schedule of 12 epochs.

![Reconstruction performance against bottleneck size and comparison with the U-Net architecture.](results/ablation_psnr.png)

*Figure: Reconstruction performance against bottleneck size and comparison with the U-Net architecture.*

The table below shows mean PSNR across three seeds at approximately 50% missing.

| Mask type | 4 | 16 | 64 | 256 | U-Net (64) |
|---|---:|---:|---:|---:|---:|
| One rectangle | 15.15 | 15.75 | 16.26 | 16.10 | 16.13 |
| Random pixels | 17.33 | 19.00 | 20.11 | 19.87 | 20.82 |
| Four blocks | 16.32 | 17.41 | 18.13 | 17.99 | 18.13 |

Increasing the bottleneck size from 4 to 16 and then from 16 to 64 consistently improved reconstruction across all three mask types.

This makes sense because a very small bottleneck limits how much information the encoder can pass to the decoder.

Random pixel masks were particularly affected by the smallest bottleneck, possibly because reconstructing scattered pixels requires preserving a lot of fine spatial detail.

However, increasing the bottleneck from 64 to 256 did not improve performance. In fact, the scores were slightly lower across all 12 experimental settings.

This was not what I initially expected.

My first assumption was that giving the model more space to encode information would lead to better reconstruction. However, increasing the bottleneck also increases the number of trainable parameters.

The 256-dimensional model has roughly three times as many parameters as the 64-dimensional model, but I trained both for the same number of epochs.

It is possible that the larger model simply needed more training.

Since I did not run a longer training schedule, I cannot conclude that larger bottlenecks are inherently worse. What I can conclude is that increasing the bottleneck beyond 64 did not improve performance under my experimental setup.

### Adding skip connections

In the original autoencoder, all information has to pass through the bottleneck before reaching the decoder.

In the U-Net architecture, I added skip connections that allow earlier encoder feature maps to be passed directly to corresponding decoder layers.

The idea is that the decoder can access spatial information at a higher resolution without requiring everything to be compressed into the latent vector.

Interestingly, the effect of skip connections depended heavily on the mask type.

For random pixel masks, the U-Net improved reconstruction by approximately 0.7 dB at 50% missing and 1.7 dB at 10% missing. The improvement was consistent across all three seeds.

For four block masks, the original autoencoder and U-Net achieved the same mean PSNR of 18.13 dB at 50% missing.

For rectangle masks, the U-Net performed slightly worse, achieving 16.13 dB compared to 16.26 dB for the original autoencoder. In five of the six comparisons between seeds that I made at 10% and 50% missing, the U-Net performed slightly below the original model.

The differences for rectangles and blocks were small, so I would not interpret them as strong evidence that skip connections are harmful.

Instead, I think the more interesting conclusion is that skip connections were useful for one particular type of missing information but did not provide a clear benefit for the others.

This connects back to my earlier explanation about local context.

With randomly missing pixels, useful information is distributed throughout the visible parts of the image. Skip connections can make that information more accessible to the decoder.

However, when a large continuous region is missing, there is much less local information available about the centre of that region. The model may need to rely more heavily on what it has learned about the overall structure of the image.

The results are consistent with this explanation, but I would need a more controlled experiment to establish whether the availability of local context is actually responsible for the difference.

## 6. Connecting the project to what we learned in Deep Learning

One of the things I liked about this project was that it allowed me to combine several concepts we covered throughout the semester and actually see how they affected a model's behaviour.

### Autoencoders and learned representations

When we learned about autoencoders, I found the idea of compressing an input into a latent representation particularly interesting.

In this project, the bottleneck forces the model to decide which information about an image is useful enough to preserve.

By experimenting with different bottleneck sizes, I was able to explore how limiting this representation affects reconstruction and whether giving the model additional capacity necessarily improves performance.

### Convolutional neural networks and inductive bias

Convolutional layers use local receptive fields and shared weights, which makes them useful for learning spatial patterns such as edges, textures and shapes.

This allows a relatively small network to learn useful representations of images without treating every pixel independently.

The difference between random pixel and rectangle masks is also interesting in this context because convolutional networks can take advantage of local relationships when surrounding information is available.

### Loss functions and their consequences

Before this course, I mostly thought of the loss function as something we minimise to improve a model.

This project made me think more about what the loss function actually encourages the model to do.

Using masked MSE allowed me to prioritise the missing pixels. However, MSE also encourages the model to predict an average of plausible outputs when multiple reconstructions are possible.

This helps explain why some of my reconstructions were blurry or why the model sometimes produced a more generic version of a garment rather than preserving its individual details.

### Skip connections

We discussed skip connections when learning about architectures such as ResNets.

Implementing them in my own project helped me understand their purpose beyond simply knowing that they exist.

In the U-Net, skip connections provide an additional pathway through which spatial information can reach the decoder.

What I found interesting was that adding these connections did not automatically improve everything. Their usefulness depended on the structure of the information available in the input.

### Generalisation and distribution shift

This was probably the strongest connection between my project and the course.

The model performed very well on held out clothing images, but this did not mean that it would perform well on other types of images.

Even changing the mask type, without changing the dataset itself, caused substantial performance differences.

This helped me understand the difference between learning a useful representation for a particular distribution and learning something that can generalise across distributions.

### Experimental design and evaluation

I also learned that evaluating a model involves much more than reporting a final loss or accuracy value.

Using the same masks for all methods, comparing against simple baselines, checking for information leakage, evaluating multiple training seeds and investigating failure cases were all important parts of understanding whether my results were meaningful.

In particular, looking at the worst reconstructions taught me things about the model that I would not have learned from average PSNR values alone.

## 7. What did not work and what I would do differently

Not everything I expected to happen actually happened, and there are several limitations I would want to address if I continued working on this project.

- I did not find a sharp breaking point. I initially expected there to be a percentage of missing information beyond which reconstruction quality would suddenly collapse. Instead, performance decreased gradually across the range I tested.

- A larger bottleneck did not necessarily improve performance. The 256-dimensional model performed slightly worse than the 64-dimensional model. Since I used the same training schedule for both, I would want to train the larger model for longer before making any stronger conclusions.

- Skip connections did not improve every reconstruction task. Although they helped with random pixel masks, they did not provide a clear benefit for rectangles or four blocks.

- The explanation involving local context remains a hypothesis. I believe the amount of surrounding information helps explain why scattered missing pixels are easier to reconstruct, but I did not directly control for how much of the actual garment was hidden. Removing background pixels and removing important garment pixels can have very different consequences.

- The training dataset is relatively simple. Fashion-MNIST consists of small grayscale images. The results may not hold for larger, coloured or more visually complex images. I would like to repeat the experiments on something like CIFAR-10.

- The model generalises poorly outside its training domain. Its performance on digits, photographs and faces shows that learning representations of clothing is not the same as learning a general reconstruction method. The external test sets also have limitations. The photo patches come from only 15 source images and are therefore not independent, while the face dataset contains only 200 images.

- My evaluation metrics do not fully capture perceptual quality. PSNR and MSE measure similarity between pixels but do not necessarily reflect whether a reconstruction looks realistic. I did not experiment with perceptual metrics such as LPIPS or adversarial losses.

- The models could benefit from longer training. The training and validation curves were still decreasing at epoch 12, so longer training could potentially change some of the architecture comparisons.

Finally, one thing I originally wanted to investigate but did not get to was what information the 64-dimensional latent representation actually contains.

For example, I would have liked to train a simple classifier on the latent representations to see whether the garment category could still be identified when 70% of the image was missing.

I think this would have been an interesting extension because it would allow me to study what the model preserves internally, rather than only studying the final reconstructed image.

## 8. Final thoughts

When I started this project, I was primarily interested in whether a neural network could reconstruct an image when parts of it were missing.

By the end, I found myself more interested in why the model could reconstruct certain images and not others.

The results showed that the amount of missing information is only part of the problem. The spatial arrangement of that information, the architecture of the model and the distribution it learned from all affect what it can recover.

What I found particularly interesting was that the same learned representations that allowed the model to outperform classical methods on clothing images could actually hurt its performance on unfamiliar images.

The model could produce something plausible without necessarily producing something correct.

For me, this was an important reminder that good performance on a particular task does not necessarily mean that a model has learned a general solution. Understanding where a model fails can be just as informative as understanding where it succeeds.

## 9. Reproducing the experiments

All experiments can be run on a laptop CPU without requiring a GPU or paid computational resources.

The GitHub repository includes the implementation, trained weights, tests, results, figures and an interactive browser demo.

After cloning the repository, install the dependencies:

```bash
pip install -r requirements.txt
```

Run the tests:

```bash
pytest -q
```

Reproduce the main results using the included trained weights:

```bash
python evaluate.py
```

For a smaller training experiment that takes approximately 10 to 30 seconds:

```bash
python train.py --kind rect --quick
```

To train the rectangle mask model using the full training schedule of 12 epochs:

```bash
python train.py --kind rect --epochs 12
```

The reported full training time is approximately 1.6 minutes per main model on a CPU with two cores. Actual runtime may vary depending on the machine.

The README contains more detailed reproduction instructions, information about the datasets, trained weights and computational requirements.

### Try it yourself

The repository also includes an interactive demo that allows you to choose an image, remove pixels yourself and compare how different trained models reconstruct the missing information.

You can experiment with different mask types, missing percentages, bottleneck sizes and architectures, as well as images from outside the training distribution.

After cloning the repository, open `demo/index.html` directly in your browser. The demo runs the trained models locally without requiring a separate Python environment.

Tools and datasets: PyTorch, Fashion-MNIST, MNIST, NumPy, scikit-image and OpenCV.

The experimental results presented in this article are available in the repository's `results/` directory, along with the scripts used to generate them.
