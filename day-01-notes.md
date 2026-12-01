# Day 1 — Learning Notes

**Program:** 45-Day AI Builder Program  
**Focus:** Development setup, machine-learning foundations, shell basics, linear algebra, and internet fundamentals.

> These notes summarize the topics listed in the Day 1 learning path. Add your own examples or corrections as you review them.

## 1. Machine-learning foundations

Machine learning uses data to fit a model that can make predictions or identify patterns. In supervised learning, examples include inputs and known target outputs; the model learns a relationship from those examples.

- **Regression** predicts a continuous value, such as a measurement.
- **Classification** predicts a category or class.
- A model is trained on examples, then used to make predictions on new inputs. The training objective should reflect how prediction errors are measured.

### Linear regression and gradient descent

Linear regression represents a prediction as a weighted combination of input features. For one feature, a simple form is:

```text
prediction = weight × input + bias
```

A cost function measures how far predictions are from target values. For squared error, larger errors contribute more to the cost. Gradient descent repeatedly adjusts the weights and bias in the direction that reduces the cost.

- The **gradient** indicates how the cost changes as parameters change.
- The **learning rate** controls the size of each update: too large can overshoot; too small can make learning very slow.
- Training means iteratively updating parameters and checking whether the cost decreases.

## 2. Shell and developer workflow

A terminal provides a text-based way to interact with the computer. A shell reads commands and runs programs, which is useful for navigating files and combining development tools.

Common commands to practise:

```bash
pwd       # show the current directory
ls        # list files
cd <dir>  # change directory
mkdir     # create a directory
git status
```

A basic Git workflow is to inspect changes, stage the files you intend to save, commit them with a descriptive message, and push the commit to the remote repository.

## 3. Vectors, linear combinations, and transformations

- A **vector** is an ordered set of values that can represent a point, direction, or features.
- A **linear combination** scales vectors and adds the results.
- The **span** is the set of vectors that can be formed from those combinations.
- A **basis** is a set of independent vectors that can represent every vector in the space through linear combinations.
- A **matrix** represents a linear transformation: it maps input vectors to output vectors. Understanding what happens to basis vectors helps explain the transformation.

These ideas provide mathematical language for representing data and for understanding operations used in machine learning.

## 4. How the internet works

The basic interaction is **client–server**: a client (such as a browser or app) sends a request, and a server processes it and returns a response.

- An **IP address** identifies a machine or network interface so data can be routed to it.
- A **packet** is a small unit of data sent across a network; a larger communication is carried in packets.

## 5. Day 1 setup checklist

- [ ] Python installed and runs from the terminal
- [ ] VS Code installed
- [ ] Git installed and configured
- [ ] Claude Code installed and available in the development environment
- [x] GitHub repository `intern-45-days` created
- [x] Day 1 notes added to this repository

## 6. Key takeaway

Day 1 connects the mathematical foundations of learning from data with the practical tools used to build software. Linear regression provides a concrete example of fitting a model, while the shell and Git provide a repeatable way to work on and preserve code.

## Day 1 lesson links

- [Stanford CS229 — Machine Learning Lecture 1](https://www.youtube.com/watch?v=jGwO_UgTS7I)
- [Stanford CS229 — Linear Regression and Gradient Descent (Lecture 2)](https://www.youtube.com/watch?v=4b4MUYve_U8)
- [Missing Semester — Course Overview and Introduction to the Shell](https://www.youtube.com/watch?v=MSgoeuMqUmU)
- [3Blue1Brown — Vectors](https://www.youtube.com/watch?v=fNk_zzaMoSs)
- [3Blue1Brown — Linear combinations, span, and basis vectors](https://www.youtube.com/watch?v=k7RM-ot2NWY)
- [3Blue1Brown — Linear transformations and matrices](https://www.youtube.com/watch?v=kYB8IZa5AuE)
- [ByteByteGo — How the Internet Works in 9 Minutes](https://www.youtube.com/watch?v=sMHzfigUxz4)
