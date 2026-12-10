defmodule WhisperCt2.Native.CudaArchs do
  @moduledoc false

  # A CUDA source build compiles the kernels for the `CUDAARCHS` list of
  # `.cargo/config.toml`. Each major CUDA release drops the oldest
  # architectures, and CUDA 13 compiles only for 7.5 and newer. So the mix
  # build hands cargo the part of that list that the installed nvcc supports.

  @config_path Path.expand("../../../.cargo/config.toml", __DIR__)
  @external_resource @config_path
  [_, archs] = Regex.run(~r/^CUDAARCHS = "([^"]+)"$/m, File.read!(@config_path))
  @archs archs

  @cuda_features ["cuda", "cuda-dynamic"]

  @doc """
  The extra environment of the cargo build: `CUDAARCHS` with the
  architectures of `.cargo/config.toml` that the installed nvcc supports,
  when `features` build CUDA. A `CUDAARCHS` that is set already wins, as in
  a plain cargo build. Without a working nvcc, CMake reports the problem.
  """
  @spec env([String.t()]) :: [{String.t(), String.t()}]
  def env(features) do
    with true <- Enum.any?(features, &(&1 in @cuda_features)),
         nil <- System.get_env("CUDAARCHS"),
         nvcc when is_binary(nvcc) <- nvcc(),
         {gpu_codes, 0} <- System.cmd(nvcc, ["--list-gpu-code"], env: [{"PATH", System.get_env("PATH", "")}]) do
      [{"CUDAARCHS", supported(@archs, gpu_codes)}]
    else
      _ -> []
    end
  end

  @doc """
  The entries of the CMake architecture list `archs` whose architecture
  appears in `gpu_codes`, the output of `nvcc --list-gpu-code`.
  """
  @spec supported(String.t(), String.t()) :: String.t()
  def supported(archs, gpu_codes) do
    codes = for "sm_" <> arch <- String.split(gpu_codes), into: MapSet.new(), do: arch

    archs
    |> String.split(";")
    |> Enum.filter(&(arch(&1) in codes))
    |> Enum.join(";")
  end

  # "86-real" and "86" both name the architecture 86.
  defp arch(entry), do: entry |> String.split("-") |> hd()

  # CMake takes nvcc from CUDACXX, which may carry arguments after the
  # program, then from PATH, then from CUDA_PATH. A CUDACXX that names no
  # program is left to CMake to report.
  defp nvcc do
    case System.get_env("CUDACXX", "") do
      "" -> System.find_executable("nvcc") || cuda_path_nvcc()
      cuda_cxx -> cuda_cxx |> program() |> System.find_executable()
    end
  end

  defp program(cuda_cxx) do
    if File.regular?(cuda_cxx), do: cuda_cxx, else: cuda_cxx |> String.split(" ", parts: 2) |> hd()
  end

  defp cuda_path_nvcc do
    with cuda_path when is_binary(cuda_path) <- System.get_env("CUDA_PATH"),
         nvcc = Path.join([cuda_path, "bin", "nvcc"]),
         true <- File.regular?(nvcc) do
      nvcc
    else
      _ -> nil
    end
  end
end
