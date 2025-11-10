## 2. Non-negative matrix factorization
### Concept
  - $A \approx WH$
  - Extract features, NMF exposes latent (hidden) structure in a non-negative matrix
  - $W$ contains basis components, $H$ contains weights.   
  - $r$ is the rank r so that $A_{n \times m} \approx W_{n \times r} H_{r \times m}$ and determines how many latent features are used.
  - Compression is a side effect, this is mainly about extracting the latent features.
  - positive, so no cancellation and easier interpretation
### Algorithm
- There are several algoritms that can compute the factorizations. These solve an optimization problem where the error (difference) between $A$ and $WH$ gets minimized.
- The most common way to calculate the error is $E = \| A - WH \|_F^2$
  
  This is the Frobenius norm error (that's what the small $F$ stands for), remember that the norm is defined by the inner product.

  The Frobenius inner product is:

  $\langle A, B \rangle_F = \sum_{i,j} A_{ij} B_{ij} = \operatorname{Tr}(A^T B)$

  This is the Frobenius norm

    $\| \mathbf{A} \|_F 
    = \sqrt{ \langle \mathbf{A}, \mathbf{A} \rangle_F } 
    = \sqrt{ \sum_{i,j} A_{ij}^2 } 
    = \sqrt{ \operatorname{Tr}(\mathbf{A}^T \mathbf{A}) }$

    This gives us $E$

    $\min_{W \geq 0,\ H \geq 0} \| \mathbf{A} - \mathbf{WH} \|_F^2
     = \sum_{i,j} \left( A_{ij} - (\mathbf{WH})_{ij} \right)^2$

     This is basically nothing more than subtracting $WH$ from $A$ and squaring the sum of all values. The task to minimize the error is a Nonnegative Least Squares (NNLS) problem.
- One of the common ways solve the NNLS problem is with multiplicative updates. (MU).

  MU finds a local minimum, if we initiate the algorithm with a random start we can find different solutions.
  #### MU Algorithm
  > 1. Start with a random non-negative $W$ and $H$, pick latent rank $r$.
  > 2. iteratively update $H$ and $W$ using elementwise multiplicative rule.
   <br> 
  >  $\qquad H \leftarrow H \odot \frac{W^T A}{W^T W H}, \quad W \leftarrow W \odot \frac{A H^T}{W H H^T}$
    <br> 
  > 3. Repeat until error stabalizes

     <br/> 

    **What's going on?**
   -  ⊙ and / are elementwise → keep everything non-negative
   -  We could find these formulas through taking the partial derivatives, but let's find them intuitively.
   -  We multiply each element by a factor that pulls it toward the desired value ($\odot \frac{A}{WH}$)
   -  We have the transposes there to match the basis of $\frac{A}{WH}$ to the basis of $W$ and $H$
  
## Intuition
- Instead of relating the columns and rows directly as in matrix $A$, we introduce an intermediate layer. This layer is encoded in the columns of $W$ and the rows of $H$, and it contains $r$ latent features of the data in $A$, so that $A \approx WH$ captures the essential structure of $A$.
### Why recommender systems? 
  - Example: Rows = movies, columns = users, values = ratings.
  - Most entries are zero because users rate only a few movies.
  - Factorization $WH$ fills in zeros with learned latent patterns (e.g., user preferences, movie genres).
  - Allows prediction of ratings for unrated movies based on similarity in latent factors.
### Applications (ML links)
Technically NMF itself is an unsupervised machine learning algorithm
It learns latent structure from data without labels. This is true for all Matrix Factorization. NFM specifically is also used in machine learning pipelines for feature extraction and preprocessing.
### Example / Python
### References
- https://www.geeksforgeeks.org/machine-learning/non-negative-matrix-factorization/
- https://arxiv.org/pdf/1401.5226
- https://medium.com/@quindaly/step-by-step-nmf-example-in-python-9974e38dc9f9
- https://en.wikipedia.org/wiki/Frobenius_inner_product
- https://en.wikipedia.org/wiki/Trace_(linear_algebra)