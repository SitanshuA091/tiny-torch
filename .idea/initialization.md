## **Weight initialization**
**Naive Methods**  
initialize weights as zero:-   
when we do this 
yhat = f(0) whih means just the activation function -> ReLU(0) - 1 when derivatives are taken for weights which are zero the serivatives become 0 so weights do not update at all. 
I case of using other activations such as sigmoid it results in f(0) = σ(o) = 0.5
for a single neuron with 4 input features with some a = g(z) 
z = w1x1 + w2x2 .. wnxn
to make z niot blow up or not too small
larger n -> smaller wi
small thing to do is to set
var(wi) = 1/n or 2/n
in practice   
w<sup>[l]</sup> = np.random.randn(shape)* np.sqrt(1 or 2/n<sup>[l-1]</sup>)
<em> the above version was assuming a ReLU activation function</em>
- for tanh activation we use 1/n<sup>[l-1]</sup> this is the **xavier initialization**
- for ReLU its generally believed to use 2 as a better constant
- in some other cases -> (2/n<sup>[l-1]</sup> + n<sup>[l]</sup>)

| Method | Distribution | Formula |
|---|---|---|
| Xavier Normal | Normal | $\sigma = \sqrt{\frac{2}{fan_{in}+fan_{out}}}$ |
| Xavier Uniform | Uniform | $a = \sqrt{\frac{6}{fan_{in}+fan_{out}}}$ |
| Kaiming Normal | Normal | $\sigma = \sqrt{\frac{2}{fan_{in}}}$ |
| Kaiming Uniform | Uniform | $a = \sqrt{\frac{6}{fan_{in}}}$ |


## implementation notes (utils/initialization.py)
- Shape convention: This implementation assumes weights have shape (fan_in, fan_out), matching your current matrix multiplication convention.
- Mean: Normal initialization uses mean 0. Uniform initialization is symmetric around 0, so its expected mean is also 0.
- Variance: The normal and uniform variants have matching theoretical variances for each method.
- abhi ke liye only implemented for 2D weight matrices
