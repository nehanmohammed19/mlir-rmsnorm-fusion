#matrix = affine_map<(row, col) -> (row, col)>
#row = affine_map<(row, col) -> (row)>
#col = affine_map<(row, col) -> (col)>

func.func @residual_rmsnorm(%x: tensor<7x16xf32>, %skip: tensor<7x16xf32>,
                           %weight: tensor<16xf32>) -> tensor<7x16xf32> {
  %zero = arith.constant 0.0 : f32
  %width = arith.constant 16.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %residual_init = tensor.empty() : tensor<7x16xf32>
  %residual = linalg.generic {
    indexing_maps = [#matrix, #matrix, #matrix],
    iterator_types = ["parallel", "parallel"]
  } ins(%x, %skip : tensor<7x16xf32>, tensor<7x16xf32>)
    outs(%residual_init : tensor<7x16xf32>) {
  ^bb0(%a: f32, %b: f32, %unused: f32):
    %sum = arith.addf %a, %b : f32
    linalg.yield %sum : f32
  } -> tensor<7x16xf32>

  %sum_init = tensor.empty() : tensor<7xf32>
  %zeros = linalg.fill ins(%zero : f32) outs(%sum_init : tensor<7xf32>) -> tensor<7xf32>
  %sum_squares = linalg.generic {
    indexing_maps = [#matrix, #row],
    iterator_types = ["parallel", "reduction"]
  } ins(%residual : tensor<7x16xf32>) outs(%zeros : tensor<7xf32>) {
  ^bb0(%value: f32, %acc: f32):
    %sq = arith.mulf %value, %value : f32
    %next = arith.addf %acc, %sq : f32
    linalg.yield %next : f32
  } -> tensor<7xf32>

  %out_init = tensor.empty() : tensor<7x16xf32>
  %result = linalg.generic {
    indexing_maps = [#matrix, #row, #col, #matrix],
    iterator_types = ["parallel", "parallel"]
  } ins(%residual, %sum_squares, %weight : tensor<7x16xf32>, tensor<7xf32>, tensor<16xf32>)
    outs(%out_init : tensor<7x16xf32>) {
  ^bb0(%value: f32, %sum: f32, %gain: f32, %unused: f32):
    %mean = arith.divf %sum, %width : f32
    %biased = arith.addf %mean, %eps : f32
    %inv = math.rsqrt %biased : f32
    %unit = arith.mulf %value, %inv : f32
    %scaled = arith.mulf %unit, %gain : f32
    linalg.yield %scaled : f32
  } -> tensor<7x16xf32>
  return %result : tensor<7x16xf32>
}
