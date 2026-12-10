defmodule WhisperCt2.Native.CudaArchsTest do
  @moduledoc "Tests for the CUDAARCHS that a CUDA source build hands cargo."

  # env/1 reads CUDACXX and CUDAARCHS of the whole VM.
  use ExUnit.Case, async: false

  alias WhisperCt2.Native.CudaArchs

  @configured "53-real;60-real;61-real;70-real;75-real;80-real;86"

  # `nvcc --list-gpu-code` of the CUDA 12.6 and 13.5 toolkits.
  @cuda_12_6 "sm_50 sm_52 sm_53 sm_60 sm_61 sm_62 sm_70 sm_72 sm_75 sm_80 sm_86 sm_87 sm_89 sm_90\n"
  @cuda_13_5 "sm_75 sm_80 sm_86 sm_87 sm_88 sm_89 sm_90 sm_100 sm_110 sm_103 sm_120 sm_121 sm_107\n"

  describe "supported/2" do
    test "keeps every architecture that CUDA 12 compiles" do
      assert CudaArchs.supported(@configured, @cuda_12_6) == @configured
    end

    test "drops the architectures that CUDA 13 no longer compiles" do
      assert CudaArchs.supported(@configured, @cuda_13_5) == "75-real;80-real;86"
    end
  end

  describe "env/1" do
    setup do
      saved = Map.new(["CUDACXX", "CUDAARCHS"], &{&1, System.get_env(&1)})

      on_exit(fn ->
        Enum.each(saved, fn
          {name, nil} -> System.delete_env(name)
          {name, value} -> System.put_env(name, value)
        end)
      end)

      nvcc = Path.join(System.tmp_dir!(), "whisper_ct2_nvcc_#{System.unique_integer([:positive])}")
      File.write!(nvcc, "#!/bin/sh\nprintf '#{String.trim(@cuda_13_5)}\\n'\n")
      File.chmod!(nvcc, 0o755)
      on_exit(fn -> File.rm(nvcc) end)

      System.put_env("CUDACXX", nvcc)
      System.delete_env("CUDAARCHS")
      %{nvcc: nvcc}
    end

    test "narrows the CUDAARCHS of .cargo/config.toml to the installed nvcc" do
      assert CudaArchs.env(["dnnl", "cuda-dynamic"]) == [{"CUDAARCHS", "75-real;80-real;86"}]
    end

    test "takes the program of a CUDACXX with arguments", %{nvcc: nvcc} do
      System.put_env("CUDACXX", nvcc <> " --forward-unknown-to-host-compiler")
      assert CudaArchs.env(["cuda"]) == [{"CUDAARCHS", "75-real;80-real;86"}]
    end

    test "leaves a CUDACXX that names no program to CMake" do
      System.put_env("CUDACXX", "/nonexistent/nvcc")
      assert CudaArchs.env(["cuda"]) == []
    end

    test "leaves an nvcc that fails to CMake", %{nvcc: nvcc} do
      File.write!(nvcc, "#!/bin/sh\nexit 1\n")
      assert CudaArchs.env(["cuda"]) == []
    end

    test "leaves a build without CUDA alone" do
      assert CudaArchs.env(["dnnl"]) == []
    end

    test "leaves a CUDAARCHS that is set already" do
      System.put_env("CUDAARCHS", "89")
      assert CudaArchs.env(["cuda"]) == []
    end
  end
end
